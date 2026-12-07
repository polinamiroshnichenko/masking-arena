"""final-revision: один модельный вызов S06 → детерминированная сборка с ремонтом ФИО.

stdin: {"input": "<JSON-строка задачи>", "assets_dir": ..., [parameters],
        model, model_base_url, model_request_timeout}.
stdout: {"answer": "<JSON-строка {\"text\": ...}>"}.

solve.py сам собирает контекст всех вхождений меток S06 (prepare.build_context),
задаёт модели prompt.md с этим контекстом и получает один ответ. Из ответа
используются только вставки на местах ФИО; текст вне меток берётся из
исходного reply, не-ФИО значения — точно из mapping, а каждая форма ФИО —
только дословно из меню шести падежей с ремонтом испорченного копирования и
оставленного именительного по сильной подсказке S05 (assembly.py). При
невалидном ответе модели или неразбираемом тексте — детерминированный
fallback S05.

Только стандартная библиотека и pymorphy3.
"""
import json
import sys
import urllib.request
from pathlib import Path

from assembly import build_answer
from labels import load_input
from pipeline import deterministic_answer
from prepare import build_context

HERE = Path(__file__).resolve().parent
MAX_BYTES = 1024 * 1024


def system_prompt() -> str:
    try:
        return (HERE / "prompt.md").read_text(encoding="utf-8")
    except OSError:
        return ""


def call_model(payload: dict, context: str, raw: str) -> str | None:
    """Один корректный запрос к gateway; свой цикл повторов не добавляем."""
    base = payload.get("model_base_url")
    model = payload.get("model")
    if not isinstance(base, str) or not base.strip():
        return None
    if not isinstance(model, str) or not model.strip():
        return None
    prompt = system_prompt()
    if not prompt:
        return None
    messages = [{"role": "system", "content": prompt}]
    if context:
        messages.append({"role": "user", "content": "Task context:\n" + context})
    messages.append({"role": "user", "content": raw})
    timeout = payload.get("model_request_timeout")
    try:
        timeout = float(timeout) if timeout is not None else 600.0
    except (TypeError, ValueError):
        timeout = 600.0
    request = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(
            {"model": model, "messages": messages},
            ensure_ascii=False, separators=(",", ":"),
        ).encode(errors="backslashreplace"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            return None
        content = json.loads(body)["choices"][0]["message"]["content"]
    except Exception:
        return None
    return content if isinstance(content, str) else None


def parse_text(content: str) -> str | None:
    """Достаёт значение {"text": str} из ответа модели; иначе None."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        while lines and lines[-1].strip().startswith("```"):
            lines.pop()
        text = "\n".join(lines).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("text"), str):
            return obj["text"]
    return None


def solve_task(task: dict, payload: dict) -> str:
    reply = task["reply"]
    mapping = task.get("mapping") or {}
    try:
        context = build_context(reply, mapping)
    except Exception:
        context = ""
    content = call_model(payload, context, json.dumps(task, ensure_ascii=False))
    model_text = parse_text(content) if content is not None else None
    return build_answer(task, model_text)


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
        answer = solve_task(task, payload)
    except Exception:
        try:
            answer = deterministic_answer(task["reply"], task.get("mapping") or {})
        except Exception:
            answer = json.dumps({"text": task.get("reply", "")}, ensure_ascii=False)
    print(json.dumps({"answer": answer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
