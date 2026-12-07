# Подготовка кампании `unmask2` (pii-unmask-c2) — свидетельства готовности

Дата: 2026-12-03 (подготовка повторена с пустым журналом: лимит 10, два параллельных слота оценки). Вторая кампания размаскирования; начинается с baseline `ways/baseline` без изменений.

## Условия
| | |
|---|---|
| Примеры | только `task = unmask` |
| train / public / private | 500 / 180 / 270 (`pii-ru-synth-v2-unmask`, генератор v2) |
| Метрика | `pii-mask-v2`; на наборе только из unmask — доля верно восстановленных меток |
| Лимит предложений | 10 (поднят с 6 до старта: исследователь на API, а не на подписке Pro); финалистов K = 2, итоговых N = 1 |
| release | `pii-unmask-c2` |
| Образ решателя | `pii-unmask-runner:3` `c49d444ee57f` (библиотеки как у `:2`: Python 3.12, pymorphy3 2.0.4, natasha 1.6.0, razdel 0.5.0, setuptools 75.8.0; харнес: в модельном режиме запускается `solve.py` с полями модели), 1 ГБ, 120 с на пример |
| Модель решателя | `deepseek/deepseek-v4.1-flash-1017` без режима рассуждений, через gateway арены; ключа у решателя нет; токены учитываются |
| `conditions` журнала | `pii-mask-v2+pii-unmask-runner-3+deepseek-v4.1-flash-noreason` |
| Модель исследователей | DeepSeek V4.1 Flash 1017 (`deepseek/deepseek-v4.1-flash-1017`, режим рассуждений Max) через OpenRouter в Claude Code |

## Версии и проверки
| Проверка | Результат |
|---|---|
| Пакет метрики | `evaluator.prepare freeze` + `verify`, sha256(`metric.lock.json`) = `cfa20808be36f5ab…` |
| Сервисы train / public / private | healthz 200, режим `campaign`, модельный runner (`uses_model: true`, сеть bridge, gateway через host.docker.internal) |
| Gateway | healthz ok; сквозной вызов runner → gateway → модель: ответ получен за 2.1 с, токены учтены (48) |
| `search-readiness` private (оператор) | `gate_enabled: true`, `journal_ready: true`, max 10, K 2, N 1, release `pii-unmask-c2` |
| Изоляция | в контейнере исследователя только `workspace/`, журнал, токены train и public; данных public/private, шаблонов и кода генератора v2 нет |
