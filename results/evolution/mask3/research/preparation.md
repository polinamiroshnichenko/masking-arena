# Подготовка кампании `mask3` (pii-mask-c3) — свидетельства готовности

Дата: 2026-12-03. Вторая кампания маскирования с изменёнными условиями: данные v3 с новым сидом, LLM в решателе, старт с baseline `ways/baseline` без изменений.

## Условия
| | |
|---|---|
| Примеры | только `task = mask` |
| train / public / private | 2400 / 840 / 1260 (`pii-ru-v3-mask`: половина синтетики генератора v3, половина реальных строк `redmadrobot-rnd/pii_train` в схеме кейса) |
| Метрика | `pii-mask-v2`: H(recall по классам) · √P · min(1, P/0.9)²; неверный тип метки — кредит 0.75 |
| Лимит предложений | 12; финалистов K = 3, итоговых N = 1 |
| release | `pii-mask-c3` |
| Образ решателя | `pii-mask-runner:3` `a52a6cd04a43` (Python 3.12, natasha 1.6.0, razdel 0.5.0, setuptools 75.8.0; в модельном режиме запускается `solve.py` с полями модели), 1 ГБ, 120 с на пример |
| Модель решателя | `deepseek/deepseek-v4.1-flash-1017` без режима рассуждений, через gateway арены; ключа у решателя нет; токены учитываются; попытка gateway 30 с, повторы с паузой от 2 с |
| `conditions` журнала | `pii-mask-v3+pii-mask-runner-3+deepseek-v4.1-flash-noreason` |
| Модель исследователей | DeepSeek V4.1 Flash 1017 (`deepseek/deepseek-v4.1-flash-1017`, режим рассуждений Max) через OpenRouter в Claude Code |

## Версии и проверки
| Проверка | Результат |
|---|---|
| Данные | все примеры имеют корректную структуру, ответ по эталону получает 1.0 на каждом примере, общих текстов, шаблонов и семейств реальных строк между split нет, доли классов совпадают по split |
| Пакет метрики | `evaluator.prepare freeze` + `verify`, sha256(`metric.lock.json`) = `cfa20808be36f5ab…`, побайтно как у `mask2` |
| Сервисы train / public / private | healthz 200, режим `campaign`, модельный runner (`uses_model: true`, сеть bridge, gateway через host.docker.internal), 4 параллельных слота оценки |
| Gateway | healthz ok |
| Решатель в образе | baseline через модельный runner — валидный ответ за 3.5 с, 0 токенов; тестовая программа оператора с одним вызовом модели — ответ за 1.4 с, 18 токенов (учтены в каталоге учёта кампании) |
| `search-readiness` private (оператор) | `gate_enabled: true`, `journal_ready: true`, max 12, K 3, N 1, release `pii-mask-c3` |
| Изоляция | в контейнере исследователя только `workspace/`, журнал, токены train и public; данных public/private, шаблонов, кода генераторов v2/v3 и решений `mask2` нет |
