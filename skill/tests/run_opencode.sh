#!/bin/sh
# B-8.2/B-8.3: две задачи на естественном языке для агента OpenCode (open source, MIT) с подключённым навыком
# и программная проверка результата.
#
#   OPENROUTER_API_KEY=... sh skill/tests/run_opencode.sh [WORKDIR]
#
# Модель агента и решателя unmask — deepseek/deepseek-v4.1-flash-1017 через OpenRouter (как в арене).
# Навык подключается как проектный: WORKDIR/.opencode/skills/pii-mask-ru → skill/.
set -eu
SKILL=$(cd "$(dirname "$0")/.." && pwd)
WORK=${1:-$(mktemp -d)}
MODEL=${PII_AGENT_MODEL:-deepseek/deepseek-v4.1-flash-1017}
: "${OPENROUTER_API_KEY:?нужен OPENROUTER_API_KEY}"

mkdir -p "$WORK/.opencode/skills"
ln -sfn "$SKILL" "$WORK/.opencode/skills/pii-mask-ru"
cat > "$WORK/opencode.json" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "provider": {
    "openrouter-compat": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "OpenRouter",
      "options": {"baseURL": "https://openrouter.ai/api/v1", "apiKey": "{env:OPENROUTER_API_KEY}"},
      "models": {"$MODEL": {"name": "$MODEL"}}
    }
  },
  "permission": {"bash": "allow", "edit": "allow", "webfetch": "deny"}
}
EOF
cp "$SKILL/tests/fixtures/letter.txt" "$SKILL/tests/fixtures/reply.txt" "$WORK/"
cp "$SKILL/tests/fixtures/table.json" "$WORK/reply_table.json"
cd "$WORK"
[ -d .git ] || git init -q

export PII_LLM_API_KEY="$OPENROUTER_API_KEY"
# чистое окружение OpenCode: своя база сессий и кэш, без глобальной конфигурации пользователя
export XDG_DATA_HOME="$WORK/.xdg/data" XDG_STATE_HOME="$WORK/.xdg/state" XDG_CACHE_HOME="$WORK/.xdg/cache" \
  XDG_CONFIG_HOME="$WORK/.xdg/config"

if [ "${SETUP_ONLY:-}" = 1 ]; then  # живое демо: папка готова, агент запускается вручную в интерактивном режиме
  cat > "$WORK/start.sh" <<EOF
#!/bin/sh
# Демо навыка pii-mask-ru в OpenCode. Ключ: OPENROUTER_API_KEY в окружении.
cd "$WORK"
export PII_LLM_API_KEY="\$OPENROUTER_API_KEY"
export XDG_DATA_HOME="$WORK/.xdg/data" XDG_STATE_HOME="$WORK/.xdg/state" XDG_CACHE_HOME="$WORK/.xdg/cache" XDG_CONFIG_HOME="$WORK/.xdg/config"
exec opencode -m "openrouter-compat/$MODEL"
EOF
  chmod +x "$WORK/start.sh"
  echo "Папка демо: $WORK"
  echo "Запуск агента: OPENROUTER_API_KEY=... $WORK/start.sh"
  echo "Проверка: python3 $SKILL/tests/check.py mask $WORK   и   python3 $SKILL/tests/check.py unmask $WORK"
  exit 0
fi

echo "== Задача 1: маскирование"
opencode run --format json -m "openrouter-compat/$MODEL" \
  "В файле letter.txt письмо с персональными данными. Подготовь его к отправке во внешнюю языковую модель: \
обезличь с помощью навыка pii-mask-ru. Обезличенный текст сохрани в masked.txt, таблицу замен — в table.json." \
  > events_mask.jsonl
python3 "$SKILL/tests/check.py" mask "$WORK" events_mask.jsonl

echo "== Задача 2: восстановление"
opencode run --format json -m "openrouter-compat/$MODEL" \
  "Внешняя модель вернула ответ reply.txt с метками вместо персональных данных; таблица замен — reply_table.json. \
Верни в ответ реальные данные в правильных падежах с помощью навыка pii-mask-ru и сохрани результат в restored.txt." \
  > events_unmask.jsonl
python3 "$SKILL/tests/check.py" unmask "$WORK" events_unmask.jsonl
echo "Все проверки пройдены. Журналы агента: $WORK/events_*.jsonl"
