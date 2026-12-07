"""Детерминированный запасной решатель unmask (немодельный режим).

stdin: {"input": "<JSON-строка>", "assets_dir": ..., [parameters]}
stdout: {"answer": "<JSON-строка {\"text\": ...}>"}.

Без модели: не-ФИО значения точно из mapping, падеж ФИО — детерминированные
правила S05 (предлоги, управляющие глаголы/существительные, согласование,
хвост-подсказка), склонение pymorphy3. В модельном режиме runner этот файл не
исполняет; основная ветка — prepare.py + prompt.md.
"""
import json
import sys

from labels import load_input
from pipeline import build_deterministic_text, occurrences_with_context, resolve_cases


def solve_unmask(task: dict) -> str:
    reply = task["reply"]
    mapping = task.get("mapping") or {}
    infos = occurrences_with_context(reply, mapping)
    resolve_cases(reply, infos, {})
    text = build_deterministic_text(reply, infos)
    return json.dumps({"text": text}, ensure_ascii=False)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        raw = payload["input"]
        if not isinstance(raw, str):
            raise ValueError("input must be a string")
        task = load_input(raw)
    except Exception:
        print(json.dumps({"answer": json.dumps({"text": ""}, ensure_ascii=False)},
                         ensure_ascii=False))
        return
    try:
        answer = solve_unmask(task)
    except Exception:
        answer = json.dumps({"text": ""}, ensure_ascii=False)
    print(json.dumps({"answer": answer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
