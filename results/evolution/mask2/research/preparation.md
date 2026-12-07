# Подготовка кампании `mask2` (pii-mask-c2) — свидетельства готовности

Дата: 2026-12-02 (данные v2 перегенерированы, подготовка повторена с пустым журналом). Вторая кампания маскирования после пилота `pii-mask-c1`, остановленного человеком на 6 из 12 предложений (данные v1 насытились). Начинается с baseline `ways/baseline` без изменений.

## Условия
| | |
|---|---|
| Примеры | только `task = mask` |
| train / public / private | 1200 / 420 / 630 (`pii-ru-synth-v2-mask`, генератор v2) |
| Метрика | `pii-mask-v2`: H(recall по классам) · √P · min(1, P/0.9)²; неверный тип метки — кредит 0.75 |
| Лимит предложений | 12; финалистов K = 3, итоговых N = 1 |
| release | `pii-mask-c2` |
| Образ решателя | `pii-mask-runner:2` `e3d67215bede` (Python 3.12, natasha 1.6.0 — NER, морфология, синтаксис, лемматизация; razdel 0.5.0; setuptools 75.8.0), без сети, 1 ГБ, 60 с на пример; загрузка моделей natasha ≈ 0.5 с |
| `conditions` журнала | `pii-mask-v2+pii-mask-runner-2` |
| Модель исследователей | DeepSeek V4.1 Flash 1017 (`deepseek/deepseek-v4.1-flash-1017`, режим рассуждений Max) через OpenRouter в Claude Code; AA Intelligence Index v5.0.2 = 32 — это и есть эталон правила курса «не ниже DeepSeek Flash» (проверено 2026-12-01) |

## Версии и проверки
| Проверка | Результат |
|---|---|
| Пакет метрики | `evaluator.prepare freeze` + `verify`, sha256(`metric.lock.json`) = `cfa20808be36f5ab…`, `aggregation_input: report` |
| Семантические тесты метрики и данных | все проходят (52) |
| Сервисы train / public / private | healthz 200, режим `campaign`, журнал готов |
| `search-readiness` private (оператор) | `gate_enabled: true`, `journal_ready: true`, max 12, K 3, N 1, release `pii-mask-c2` |
| Решатель в образе | baseline через runner арены (`main.py`, без сети, read-only) — валидные ответы |
| Изоляция | в контейнере только `workspace/`, журнал, токены train и public; данных public/private, шаблонов и кода генератора v2 нет |
