# Барьер ПДн: маскирование персональных данных, выращенное на арене

Барьер стоит между агентом и внешней LLM. Перед отправкой он заменяет персональные данные метками (`[ФИО_1]`, `[ТЕЛЕФОН_1]`), а в ответе модели возвращает реальные значения в правильной грамматической форме («Уважаемому [ФИО_1]» → «Уважаемому Иванову Ивану Ивановичу»). Решение выращивается эволюцией на арене DeepPavlov и упаковывается в навык агента.

**Статус: ЧП3.** Обе кампании прошли от baseline до исчерпания лимита, финализации и private. Решения упакованы в навык и проверены агентом в open-source харнесе. Бонусная кампания `mask3` с изменёнными условиями (B-5.3) тоже завершена: арена пришла к другому механизму — раздел «Бонус» в [docs/evolution.md](docs/evolution.md).

- Разбор эволюции (кривые, AUC, родословная, мутации, абляции, переобучение) — [docs/evolution.md](docs/evolution.md).
- Решение своими словами — [docs/solution.md](docs/solution.md).
- Навык — [skill/SKILL.md](skill/SKILL.md), тесты агентом — [skill/tests/](skill/tests/README.md).
- Результаты прогонов: [results/](results/README.md) — журналы арены, код всех кандидатов, private, абляции, графики. Трейсы исследователя (сессии Claude Code, сжатый JSONL) — `results/evolution/mask2/traces/`, `results/evolution/unmask2/traces/`. Трейсы агента в тесте навыка — `results/skill/`.
- Как устроена арена — [docs/arena.md](docs/arena.md); домен — [docs/domain.md](docs/domain.md); решения — [docs/adr/](docs/adr/).

## Итог в одной таблице

| Кампания | Решатель | baseline (private) | победитель (private) | train / public победителя | внешняя проверка |
|---|---|---|---|---|---|
| `mask2` — маскирование, 12 предложений, K=3 | без сети и LLM | 0.240 | **S12 0.912** (IoU 0.899, macro-F2 0.925) | 0.996 / 0.947 | redmadrobot pii_benchmark, срез: 0.646 (baseline 0.000) |
| `unmask2` — восстановление с падежами, 10 предложений, K=2 | + LLM (DeepSeek V4.1 Flash) | 0.394 | **S10 0.919** | 0.973 / 0.950 | — |
| `mask3` — бонус: данные v3, LLM, старт с baseline, 12 предложений, K=3 | + LLM | 0.237 | **S06 0.952** (LLM как NER + программная проверка) | 0.965 / 0.960 | S12 из mask2 на тех же данных: 0.800 |

Метрика маскирования v2: `H(recall по 10 классам) · √P · min(1, P/0.9)²`. За неверный тип метки ставится кредит 0.75 ([ADR-0003](docs/adr/0003-metric.md), [ADR-0008](docs/adr/0008-metric-v2-type.md)). Метрика восстановления — доля значений, восстановленных точно в нужной форме. Классические метрики (IoU, сущностные F1/F2) показаны рядом в [docs/evolution.md](docs/evolution.md) и дают тот же порядок решений.

## Структура
```
docs/domain.md        обзор домена и классических подходов
docs/arena.md         арена своими словами + smoke-проверки
docs/adr/             решения: методология, формат задачи, метрика (v1, v2 с типом метки), данные и split, решатель без LLM, две кампании, исследователь
docs/preparation.md   подготовка арен по prepare.md: версии, проверки, готовность private, отличия развёртывания
docs/real-check-guidelines.md   правила разметки реальных документов (проверочная выборка вне поиска)
docs/evolution.md, solution.md   разбор эволюции (B-6), решение (B-7)
case/                 кейс арены (по cases/template): задача, данные, метрика, кампания, baseline
  dataset/            train.jsonl, manifest.json, generator/ (код генератора)
  metric/             замораживаемый пакет метрики: metric.json, score.py, aggregate.py, pii_metric.py, policy.json
  tests/              тесты метрики (включая жульнические ответы), данных и baseline
  ways/baseline/      стартовый кандидат
tools/                оценка кандидатов, бутстрэп, стратегии, параметры метрики, разметка, отчёт эволюции, smoke
deploy/local/         операторский контур двух арен (arena_ops.py), условия и стартовые промпты кампаний
deploy/runner/        образы решателя mask / unmask (закреплённые библиотеки)
deploy/researcher/    контейнер исследователя (Claude Code) и скрипт запуска
results/              сырые результаты: evolution/<кампания>/ (журнал, кривая, код всех кандидатов, записи исследователя), skill/ (журналы агента)
skill/                навык: SKILL.md, scripts/ (CLI + решатели S12 и S10), requirements.txt, tests/ (OpenCode)
operator/             закрытый контур оператора (вне Git): шаблоны генератора, public/private, состояние арен, реальная выборка
data_idd/             реальные документы от автора (вне Git)
```

## Как воспроизвести
Нужны [uv](https://docs.astral.sh/uv/) и (для smoke runner) Docker. Python 3.12 и зависимости закреплены в `uv.lock`.

```bash
uv sync
uv run pytest                                   # 44 теста; операторские пропускаются без operator/

# baseline на train → results/baseline/train/{report.json, per_example.jsonl, answers.jsonl}
uv run python tools/evaluate.py --candidate case/ways/baseline --data case/dataset/train.jsonl --out results/baseline/train

# поведение метрики на эталонных и жульнических стратегиях (таблица ADR-0003)
uv run python tools/reference_strategies.py --data case/dataset/train.jsonl \
    --baseline results/baseline/train/answers.jsonl --out results/metric_sensitivity

# шум метрики для обоснования размеров split
uv run python tools/bootstrap.py --per-example results/baseline/train/per_example.jsonl \
    --sizes 200,400,600,900 --reps 300 --out results/data/bootstrap_baseline.json
uv run python tools/evaluate.py --candidate results/probes/robust_placeholders --data case/dataset/train.jsonl --out /tmp/probe
uv run python tools/bootstrap.py --per-example results/baseline/train/per_example.jsonl \
    --paired /tmp/probe/per_example.jsonl --sizes 200,400,600,900 --reps 300 --out results/data/bootstrap_paired_probe.json

# арена: smoke и прогон кейса через её код
git clone https://gitlab.deeppavlov.ai/deeppavlov/arena.git external/arena   # проверено на 7cb90b8
(cd external/arena && uv sync --frozen && uv run python -m evaluator.smoke)
(cd external/arena && PYTHONDONTWRITEBYTECODE=1 uv run python -m evaluator.prepare freeze \
    --metric ../../case/metric --output /tmp/pii-metric && uv run python -m evaluator.prepare verify --metric /tmp/pii-metric \
    && PYTHONPATH=. uv run python ../../tools/arena_smoke.py --frozen /tmp/pii-metric \
       --data ../../case/dataset/train.jsonl --answers ../../results/baseline/train/answers.jsonl --limit 200)
bash tools/runner_smoke.sh case/ways/baseline case/dataset/train.jsonl 20

# чувствительность метрики к её параметрам (ADR-0003)
uv run python tools/metric_params.py --data case/dataset/train.jsonl \
    --baseline results/baseline/train/answers.jsonl --out results/metric_sensitivity/params.md

# только у оператора (нужен operator/): две арены
docker build -f deploy/runner/Dockerfile --build-context arena=external/arena --build-arg CAMPAIGN=mask -t pii-mask-runner:1 .
docker build -f deploy/runner/Dockerfile --build-context arena=external/arena --build-arg CAMPAIGN=unmask -t pii-unmask-runner:1 .
docker build -f deploy/researcher/Dockerfile --build-context arena=external/arena -t pii-researcher:1 .
uv run python deploy/local/arena_ops.py prepare mask && uv run python deploy/local/arena_ops.py start mask
uv run python deploy/local/arena_ops.py readiness mask
bash deploy/researcher/run.sh mask start          # затем: run.sh mask continue
uv run python tools/evolution_report.py mask      # кривая, AUC, родословная → results/evolution/mask/

# только у оператора: проверка на реальных документах
uv run python tools/annotate.py apply --docs operator/real_check/docs --spec operator/real_check/spec.json
uv run python tools/annotate.py build --docs operator/real_check/docs --out operator/real_check/real.jsonl
uv run python tools/evaluate.py --candidate case/ways/baseline --data operator/real_check/real.jsonl

# только у оператора (нужен operator/): генерация split и public-оценка
uv run python case/dataset/generator/generate.py --split public --n-mask 420 --n-unmask 180 --out operator/data/public.jsonl
uv run python tools/evaluate.py --candidate case/ways/baseline --data operator/data/public.jsonl --out operator/results/baseline/public

# кампании mask2 / unmask2 / mask3 (оператор): данные v2 и v3, подготовка, сервисы, исследователь, private
uv run python -m case.dataset.generator.generate2 --split public --n 420 --out operator/data_v2/public.jsonl
uv run python -m case.dataset.generator.generate2 --split public --n 180 --task unmask --out operator/data_v2_unmask/public.jsonl
uv run python -m case.dataset.generator.generate3 --split public --out operator/data_v3/public.jsonl
uv run python deploy/local/arena_ops.py prepare mask2 && uv run python deploy/local/arena_ops.py start mask2
bash deploy/researcher/run.sh mask2 start
uv run python deploy/local/arena_ops.py submit-private mask2 --bundle "$PWD/operator/arena/mask2/workspace/cases/pii-masking-ru/campaigns/mask2/finalists.json"

# цифры docs/evolution.md: кривые, AUC, родословная (из журналов арены)
uv run python tools/evolution_report.py mask2       # → results/evolution/mask2/
uv run python tools/evolution_report.py unmask2     # → results/evolution/unmask2/
# baseline на private (оператор; попытку private не расходует)
uv run python tools/evaluate.py --candidate results/evolution/mask2/candidates/S01 \
    --data operator/arena/mask2/data/private.jsonl --out operator/eval_private/mask2-S01
uv run python tools/evaluate.py --candidate results/evolution/unmask2/candidates/S01 \
    --data operator/arena/unmask2/data/private.jsonl --out operator/eval_private/unmask2-S01
# классические метрики финалистов на private: IoU, macro/micro F1/F2, открытые сущности
uv run python tools/classic_metrics.py --data operator/arena/mask2/data/private.jsonl \
    --details 'operator/arena/mask2/state/private/*/details/*.json'
# внешняя проверка на redmadrobot-rnd/pii_benchmark (test.csv с Hugging Face)
python -I tools/external_rmr.py convert test.csv operator/external/rmr.jsonl
uv run --with natasha==1.6.0 --with setuptools==75.8.0 python tools/evaluate.py \
    --candidate results/evolution/mask2/candidates/S12 --data operator/external/rmr.jsonl --out operator/external/S12
uv run python tools/external_rmr.py score operator/external/rmr.jsonl operator/external/S12/answers.jsonl

# абляции на public (B-6.4) → results/ablations/summary.json
uv run python tools/evaluate.py --candidate results/evolution/mask2/candidates/S12 \
    --data operator/arena/mask2/data/public.jsonl --out operator/ablations/mask2-S12-nonatasha-public   # без natasha
uv run python tools/evaluate.py --candidate results/evolution/unmask2/candidates/S10 \
    --data operator/arena/unmask2/data/public.jsonl --out operator/ablations/unmask2-S10-nollm-public   # без LLM
# шум метрики v2 (бутстрэп по документам на финалистах) и графики
uv run python tools/details_to_per_example.py 'operator/arena/mask2/state/public/*/public/*/details/S12.json' operator/noise/mask2-S12.jsonl
uv run python tools/bootstrap.py --per-example operator/noise/mask2-S12.jsonl --paired operator/noise/mask2-S10.jsonl \
    --unmask-ratio 0 --sizes 100,200,420,630 --reps 400 --out results/data/bootstrap_v2_mask.json
uv run python tools/charts.py

# навык: CLI и тест агентом в OpenCode (B-8)
skill/scripts/pii-barrier mask --input skill/tests/fixtures/letter.txt --table /tmp/table.json
OPENROUTER_API_KEY=... sh skill/tests/run_opencode.sh
```

Решатели, которым нужна natasha (S02–S12 `mask2`), локально запускаются с `uv run --with natasha==1.6.0 --with setuptools==75.8.0`. Без неё они молча переходят на запасную ветку, и качество падает.

## Модели
- Решатель `mask2` и метрика работают без LLM ([ADR-0005](docs/adr/0005-solver-without-llm.md)). Решатели `unmask2` и `mask3` могут вызывать DeepSeek V4.1 Flash 1017 без режима рассуждений через gateway арены ([ADR-0010](docs/adr/0010-unmask-with-llm.md)).
- Исследователи и оркестратор `mask2`, `unmask2` и `mask3` — **DeepSeek V4.1 Flash 1017** (режим рассуждений max) в Claude Code через OpenRouter. AA Intelligence Index v5.0.2 = 32, это эталонная модель правила курса ([ADR-0007](docs/adr/0007-researcher-and-deployment.md)). Пилот `mask` вёл Claude Sonnet 5.5 (effort High) по подписке Pro.
- Агент в тестах навыка — DeepSeek V4.1 Flash 1017 в OpenCode 1.17.9.
- Для написания шаблонов генератора, кода инфраструктуры и документации использовался Claude Code.
