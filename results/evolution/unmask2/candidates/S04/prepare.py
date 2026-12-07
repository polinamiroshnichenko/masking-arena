"""Подготовка контекста для модельного режима runner (гибрид).

stdin: {"input": "<JSON-строка задачи>", "assets_dir": ...}
stdout: {"context": "<JSON с draft и names>"}. Модель не вызывается.

В гибриде контекст — это черновик с уже подставленными значениями и
подсказками по вхождениям ФИО; модель правит только падежные формы имён.
"""
import json
import sys

from labels import build_draft, canonical_map, draft_context, find_labels, load_input


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        raw = payload.get("input")
        if not isinstance(raw, str):
            raise ValueError("input must be a string")
        task = load_input(raw)
        reply = task["reply"]
        occurrences = find_labels(reply)
        canon = canonical_map(task.get("mapping") or {})
        draft, places = build_draft(reply, occurrences, canon) if occurrences else (reply, [])
        context = json.dumps(draft_context(draft, places), ensure_ascii=False)
    except Exception:
        context = ""
    print(json.dumps({"context": context}, ensure_ascii=False))


if __name__ == "__main__":
    main()
