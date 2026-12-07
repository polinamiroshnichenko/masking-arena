"""LLM напрямую переписывает reply по mapping (unmask).

stdin: {"input": "<JSON-строка>", "assets_dir": ..., [model, model_base_url,
model_request_timeout, parameters]}
stdout: {"answer": "<JSON-строка {\"text\": ...}>"}.

В модельном режиме один запрос к gateway; ответ модели разбирается и
чинится программно: текст вне меток берётся из исходного reply, не-ФИО
значения — точно из mapping. Без полей модели (или при сбое) — детерминированная
подстановка без склонения.
"""
import json
import sys
import urllib.request
from pathlib import Path

from labels import annotation, build_answer, load_input

HERE = Path(__file__).resolve().parent
MAX_BYTES = 1024 * 1024


def system_prompt() -> str:
    return (HERE / "prompt.md").read_text(encoding="utf-8")


def parse_content(content: str) -> str | None:
    """Достаёт текст из ответа модели; если это не JSON — возвращает как есть."""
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
    return text or None


def call_model(payload: dict, context: str) -> str | None:
    base = payload.get("model_base_url")
    model = payload.get("model")
    if not isinstance(base, str) or not base.strip():
        return None
    if not isinstance(model, str) or not model.strip():
        return None
    try:
        prompt = system_prompt()
    except OSError:
        return None
    messages = [{"role": "system", "content": prompt}]
    if context:
        messages.append({"role": "user", "content": "Task context:\n" + context})
    messages.append({"role": "user", "content": payload["input"]})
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
    if not isinstance(content, str):
        return None
    return parse_content(content)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        raw = payload["input"]
        if not isinstance(raw, str):
            raise ValueError("input must be a string")
        load_input(raw)
    except Exception:
        print(json.dumps({"answer": json.dumps({"text": ""}, ensure_ascii=False)},
                         ensure_ascii=False))
        return
    task = load_input(raw)
    context = annotation(task["reply"], task.get("mapping") or {})
    model_text = call_model(payload, context)
    answer = build_answer(raw, model_text)
    print(json.dumps({"answer": answer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
