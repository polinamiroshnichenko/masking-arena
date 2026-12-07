"""Arena runner entrypoint: stdin JSON {"input": "<task JSON>", ...} -> stdout.

Prints exactly {"answer": "<answer JSON string>"}; model fields are ignored
because this solver uses no LLM calls.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _fallback(text):
    return {"masked_text": text, "replacements": []}


def solve(task_input):
    task = json.loads(task_input)
    text = task.get("text", "") or ""
    if task.get("task", "mask") != "mask":
        return json.dumps(_fallback(text), ensure_ascii=False)
    try:
        from rules import mask_text

        answer = mask_text(text)
    except Exception:
        answer = _fallback(text)
    return json.dumps(answer, ensure_ascii=False)


def main():
    payload = json.load(sys.stdin)
    answer = solve(payload["input"])
    print(json.dumps({"answer": answer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
