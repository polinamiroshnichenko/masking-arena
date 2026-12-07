"""Подготовка контекста для модельного режима runner.

stdin: {"input": "<JSON-строка задачи>", "assets_dir": ...}
stdout: {"context": "<подсказка>"}. Модель не вызывается.
"""
import json
import sys

from labels import annotation, load_input


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        raw = payload.get("input")
        if not isinstance(raw, str):
            raise ValueError("input must be a string")
        task = load_input(raw)
        context = annotation(task["reply"], task.get("mapping") or {})
    except Exception:
        context = ""
    print(json.dumps({"context": context}, ensure_ascii=False))


if __name__ == "__main__":
    main()
