"""Гибрид: черновик с детерминированной подстановкой, LLM правит падежи ФИО.

stdin: {"input": "<JSON-строка>", "assets_dir": ..., [model, model_base_url,
model_request_timeout, parameters]}
stdout: {"answer": "<JSON-строка {\"text\": ...}>"}.

solve.py сам собирает черновик: все метки заменены значениями из mapping,
ФИО — в исходной форме. Модель получает черновик и подсказки по вхождениям
ФИО (хвост, контекст) и возвращает исправленный текст. Итог собирается
детерминированно: текст вне меток — из исходного reply, не-ФИО значения —
точно из mapping, формы ФИО — из ответа модели, если правдоподобны.
"""
import json
import sys
import urllib.request
from pathlib import Path

from labels import (
    build_answer,
    build_draft,
    canonical_map,
    draft_context,
    find_labels,
    load_input,
    name_ok,
)

HERE = Path(__file__).resolve().parent
MAX_BYTES = 1024 * 1024


def system_prompt() -> str:
    try:
        return (HERE / "prompt.md").read_text(encoding="utf-8")
    except OSError:
        return ""


def call_model(payload: dict, context: str) -> tuple[str, object] | None:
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


def parse_content(content: str):
    """Достаёт из ответа модели ("text", строка) или ("names", список)."""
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
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("text"), str):
            return "text", obj["text"]
        if isinstance(obj.get("names"), list):
            return "names", obj["names"]
    return ("text", text) if text else None


def apply_names(draft: str, places, occurrences, forms: list) -> str:
    """Подставляет формы ФИО по номерам вхождений; неизвестные — канонические."""
    by_index: dict[int, str] = {}
    for item in forms:
        if not isinstance(item, dict):
            continue
        idx = item.get("i")
        form = item.get("form")
        if type(idx) is not int or not isinstance(form, str):
            continue
        if 0 <= idx < len(occurrences) and occurrences[idx]["cls"] == "ФИО":
            by_index[idx] = form.strip()
    patched = draft
    for place in sorted(places, key=lambda p: p["start"], reverse=True):
        i = place["i"]
        if place["cls"] != "ФИО" or i not in by_index:
            continue
        form = by_index[i]
        canonical = place["text"]
        surface = occurrences[i]["surface"]
        if not name_ok(form, surface, canonical):
            continue
        start = place["start"]
        patched = patched[:start] + form + patched[start + len(canonical):]
    return patched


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
    reply = task["reply"]
    occurrences = find_labels(reply)
    canon = canonical_map(task.get("mapping") or {})
    if not occurrences:
        print(json.dumps({"answer": json.dumps({"text": reply}, ensure_ascii=False)},
                         ensure_ascii=False))
        return
    draft, places = build_draft(reply, occurrences, canon)
    context = json.dumps(draft_context(draft, places), ensure_ascii=False)
    model_text = None
    parsed = call_model(payload, context)
    if parsed is not None:
        kind, value = parsed
        if kind == "text":
            model_text = value
        else:
            model_text = apply_names(draft, places, occurrences, value)
    answer = build_answer(raw, model_text)
    print(json.dumps({"answer": answer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
