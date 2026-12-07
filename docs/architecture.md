# Блок-схема: решение и потоки данных

## 1. Барьер в работе агента (что выращено)

```mermaid
flowchart LR
    A[Агент: документ с ПДн] --> M["mask — S12 (mask2)<br/>теггер токенов (перцептрон + Viterbi)<br/>+ арбитр реквизитов с контекстом"]
    M -->|текст с метками| L[Внешняя LLM]
    M -->|таблица «метка → значение»<br/>остаётся у барьера| T[(Таблица замен)]
    T -->|"ФИО → именительный (связка навыка)"| U
    L -->|ответ с метками,<br/>в т.ч. искажёнными| U["unmask — S10 (unmask2)<br/>меню 6 падежей pymorphy3 → LLM выбирает<br/>→ выравнивание и сборка программой"]
    U -->|ответ с данными<br/>в нужном падеже| A
```

Кампания `mask2` вырастила левую часть, `unmask2` — правую. Это два отдельных этапа с общим baseline ([ADR-0006](adr/0006-two-campaigns.md)). Соединяет их навык `skill/`: CLI `pii-barrier mask|unmask`. Решатель unmask обращается к LLM, в арене — через gateway с учётом токенов, в навыке — через локальный прокси к любому OpenAI-совместимому API. Подробно — [docs/solution.md](solution.md).

## 2. Данные: от генератора до оценщиков

```mermaid
flowchart TB
    subgraph OP["Оператор (вне Git: operator/)"]
        C["Шаблоны семейств v1 + v2 (+ v3)<br/>operator/content*"]
        S["secret_v*.json: сид разбиения"]
        DIC["Открытые словари: OpenCorpora (ФИО и падежи),<br/>hflabs/city, ФИАС, hflabs/fms-unit"]
        RMR["redmadrobot-rnd/pii_train (MIT)<br/>→ real_rmr.py, схема кейса"]
        G["Генераторы generate2 / generate3<br/>(код не публикуется до финала кампании)"]
        C --> G
        S --> G
        DIC --> G
        RMR -->|"только v3"| G
        G -->|"семейства и форматы 2:1:1,<br/>стратификация по классам"| D2[("v2: mask 1200/420/630<br/>unmask 500/180/270")]
        G --> D3[("v3: mask 2400/840/1260<br/>половина — реальные строки")]
        D2 --> AD[(operator/arena/&lt;c&gt;/data)]
        D3 --> AD
        BEN["redmadrobot-rnd/pii_benchmark"] -->|"внешняя проверка вне поиска<br/>tools/external_rmr.py"| EXT[(срез 2734 текста)]
    end
    AD -->|"только train"| WS["workspace исследователя<br/>cases/pii-masking-ru/dataset/train"]
```

## 3. Одна кампания во время поиска (`unmask2`, `mask3`; `mask2` — без gateway и с сетью none)

```mermaid
flowchart LR
    subgraph RC["Контейнер pii-researcher (Claude Code, DeepSeek V4.1 Flash Max через OpenRouter)"]
        O[Оркестратор] --> R1["Исследователь<br/>git worktree"]
        O --> R2["Ревьюер / альтернативы<br/>(субагенты)"]
        WSP["/workspace: арена + кейс + train"]
    end
    J[("/search/search.sqlite3<br/>журнал: S01, S02, …")]
    R1 -->|"propose: снимок, родители, гипотеза"| J
    subgraph HOST["Хост оператора (127.0.0.1)"]
        TS["train-сервис<br/>evaluator.train"]
        PS["public<br/>ARENA_SPLIT=public"]
        PV["private<br/>ARENA_SPLIT=private"]
        MET["Замороженная метрика pii-mask-v2<br/>score.py + aggregate.py"]
        RUN["Одноразовые контейнеры runner<br/>read-only, /candidate ro, 1 ГБ, 120 с"]
        GW["gateway арены<br/>ключ OpenRouter, параметры, учёт токенов"]
        TS --> RUN
        PS --> RUN
        PV --> RUN
        RUN -->|"solve.py → model_base_url"| GW
        RUN -->|ответ| MET
    end
    GW --> LLM[DeepSeek V4.1 Flash<br/>без рассуждений]
    R1 -->|"train submit (снимок из журнала)"| TS
    TS -->|"все ответы, оценки, статистика"| R1
    O -->|"begin + pack + submit"| PS
    PS -->|только общий score| O
    O -->|"finalize: пакет ровно K финалистов"| J
    OPR[Оператор] -->|"readiness и submit пакета<br/>(private-токен только у оператора)"| PV
    PV -->|"оценки и N лучших"| OPR
    TS -. проверка снимка по журналу .-> J
    PS -. допуск по журналу .-> J
    PV -. search-readiness .-> J
```

Граница изоляции — права доступа: в контейнер исследователя смонтированы только `workspace/`, каталог журнала и submit-токены train и public. Private-токен и отправка финалистов — у оператора. Данных public/private, генераторов с шаблонами и реальной выборки в контейнере нет. Оценщики и gateway слушают только 127.0.0.1 хоста. Исследователь ходит к оценщикам через `host.docker.internal` с токеном, решатель в runner — к gateway без ключа.

## 4. Путь одного кандидата

```mermaid
sequenceDiagram
    participant Res as Исследователь
    participant J as Журнал
    participant T as train-сервис
    participant P as public-сервис
    participant Rn as runner (контейнер на пример)
    participant M as метрика
    Res->>J: propose ways/S02 (гипотеза, родитель S01) → S02
    Res->>T: train submit S02 (snapshot из журнала)
    T->>J: begin S02-train (проверка digest)
    loop 1200 примеров, 4 параллельно
        T->>Rn: stdin {input}
        Rn-->>T: stdout {answer}
        T->>M: score.py {example, answer}
    end
    T->>M: aggregate.py {results} → score
    T-->>Res: результат со статистикой по примерам
    Res->>J: (train-клиент) finish S02-train 0.956
    Res->>J: begin S02-public
    Res->>P: submit bundle(S02)
    P-->>Res: {score: 0.969}
    Res->>J: finish S02-public 0.969
```
