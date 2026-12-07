"""Двухпроходный решатель unmask (модельный и немодельный режимы).

stdin: {"input": "<JSON-строка>", "assets_dir": ..., [parameters],
        [model, model_base_url, model_request_timeout]}.
stdout: {"answer": "<JSON-строка {\"text\": ...}>"}.

Первый проход — отдельный вызов gateway по analyst.md: модель по номеру
вхождения ФИО определяет требуемый падеж по контексту, хвосту, полу и меню
шести форм. Второй проход — детерминированная сборка из исходного reply:
текст вне меток копируется символ в символ, не-ФИО значения берутся точно из
mapping, каждое ФИО заменяется формой из меню pymorphy3 для выбранного
падежа; при невалидном или отсутствующем анализе падеж выбирают
детерминированные правила S05. Без полей модели и при сбое gateway ответ
собирается тем же детерминированным путём.
"""
import json
import sys
import urllib.request
from pathlib import Path

from labels import load_input
from morph import normalize_case_code
from pipeline import analysis_hints, deterministic_answer, occurrences_with_context, resolve_cases, build_text

HERE = Path(__file__).resolve().parent
MAX_BYTES = 1024 * 1024


def analyst_prompt() -> str:
    return (HERE / "analyst.md").read_text(encoding="utf-8")


def _parse_analysis(content: str) -> dict[int, str]:
    """Достаёт {"cases": {"n": "код"}} из ответа модели; иначе пусто."""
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
        if not isinstance(obj, dict) or not isinstance(obj.get("cases"), dict):
            continue
        cases = {}
        for key, value in obj["cases"].items():
            try:
                number = int(str(key))
            except (TypeError, ValueError):
                continue
            case = normalize_case_code(value)
            if case is not None and number > 0:
                cases[number] = case
        return cases
    return {}


def call_model(payload: dict, hints: str, raw: str) -> str | None:
    """Один запрос к gateway за анализом падежей; без собственного цикла повторов."""
    base = payload.get("model_base_url")
    model = payload.get("model")
    if not isinstance(base, str) or not base.strip():
        return None
    if not isinstance(model, str) or not model.strip():
        return None
    try:
        prompt = analyst_prompt()
    except OSError:
        return None
    messages = [{"role": "system", "content": prompt}]
    if hints:
        messages.append({"role": "user", "content": "Task context:\n" + hints})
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


def solve_unmask(task: dict, analyst: dict) -> str:
    reply = task["reply"]
    mapping = task.get("mapping") or {}
    infos = occurrences_with_context(reply, mapping)
    resolve_cases(reply, infos, analyst)
    return json.dumps({"text": build_text(reply, infos)}, ensure_ascii=False)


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
        analyst = {}
        infos = occurrences_with_context(task["reply"], task.get("mapping") or {})
        if infos and any(info["forms"] is not None for info in infos):
            hints = analysis_hints(infos)
            content = call_model(payload, hints, raw)
            if content is not None:
                analyst = _parse_analysis(content)
        answer = solve_unmask(task, analyst)
    except Exception:
        try:
            answer = deterministic_answer(task["reply"], task.get("mapping") or {})
        except Exception:
            answer = json.dumps({"text": task.get("reply", "")}, ensure_ascii=False)
    print(json.dumps({"answer": answer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
