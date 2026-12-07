"""Двухпроходное извлечение ПДн: основной проход + аудит пропусков.

stdin: JSON {"input": "<json-строка задачи>", "assets_dir": ..., "parameters": ...,
             "model": ..., "model_base_url": ..., "model_request_timeout": ...}
stdout: ровно {"answer": "<json-строка ответа>"}

Первый проход повторяет базовый конвейер: модель возвращает подстроки и классы,
программа проверяет вхождения, дополняет regex-слоем структурные классы, сливает
пересечения и строит маску с точным round-trip. Второй проход — фиксированная
процедура аудита: модель получает текст и компактный список уже найденного и
возвращает только пропущенные фрагменты пяти классов (ФИО, АДРЕС,
ДАТА_РОЖДЕНИЯ, ПАСПОРТ, КАРТА); программа принимает лишь точные вхождения,
не пересекающиеся с уже замаскированным. Спаны первого прохода не удаляются.

Повторы — только технические (транспорт, HTTP, пустой/неразбираемый/обрезанный
ответ), до пяти с тем же входом; корректный ответ, включая [], не повторяется.
Общий бюджет двух проходов ограничен 105 с на пример.
"""
from __future__ import annotations

import json
import sys
import time

import assembly
import audit
import model_client
import parse_model
import prompt
import rules

MODEL_BUDGET_SECONDS = 105.0
FIRST_PASS_BUDGET_SECONDS = 70.0
AUDIT_MIN_REMAINING_SECONDS = 3.0
AUDIT_SKIP_MODEL_SPANS = 20


def _unmask(task: dict) -> dict:
    reply = task.get("reply", "")
    mapping = task.get("mapping", {})
    if isinstance(reply, str) and isinstance(mapping, dict):
        for placeholder, value in sorted(mapping.items(), key=lambda item: -len(item[0])):
            if isinstance(placeholder, str) and isinstance(value, str):
                reply = reply.replace(placeholder, value)
    return {"text": reply}


def _model_items(
    payload: dict,
    messages: list[dict],
    deadline: float,
) -> list[dict]:
    model = payload.get("model")
    base_url = payload.get("model_base_url")
    if not isinstance(model, str) or not model.strip():
        return []
    if not isinstance(base_url, str) or not base_url.strip():
        return []
    try:
        timeout = float(payload.get("model_request_timeout") or 30.0)
    except (TypeError, ValueError):
        timeout = 30.0
    try:
        return model_client.collect_items(
            model=model,
            base_url=base_url,
            timeout=timeout,
            messages=messages,
            deadline=deadline,
            parse=parse_model.parse_content,
        )
    except Exception:
        return []


def _first_pass_items(text: str, payload: dict, deadline: float) -> list[dict]:
    messages = [
        {"role": "system", "content": prompt.SYSTEM_PROMPT},
        {"role": "user", "content": "Текст:\n" + text},
    ]
    return _model_items(payload, messages, deadline)


def _should_audit(first_items: list[dict], deadline: float) -> bool:
    """Фиксированные правила: не аудировать плотный первый проход и не выходить за бюджет."""
    if len(first_items) >= AUDIT_SKIP_MODEL_SPANS:
        return False
    return time.monotonic() + AUDIT_MIN_REMAINING_SECONDS <= deadline


def _audit_spans(
    text: str,
    payload: dict,
    first_spans: list[rules.Span],
    deadline: float,
) -> list[rules.Span]:
    fragments = audit.context_fragments(text, first_spans)
    messages = [
        {"role": "system", "content": prompt.AUDIT_SYSTEM_PROMPT},
        {"role": "user", "content": audit.build_user_message(text, fragments)},
    ]
    items = _model_items(payload, messages, deadline)
    taken = [(span.start, span.end) for span in first_spans]
    return audit.locate_audit_spans(text, items, taken)


def _mask(text: str, payload: dict) -> dict:
    if not isinstance(text, str) or not text:
        return {"masked_text": text if isinstance(text, str) else "", "replacements": []}
    started = time.monotonic()
    deadline = started + MODEL_BUDGET_SECONDS
    first_deadline = min(deadline, started + FIRST_PASS_BUDGET_SECONDS)
    first_items = _first_pass_items(text, payload, first_deadline)
    try:
        model_spans = assembly.locate_model_spans(text, first_items)
    except Exception:
        model_spans = []
    try:
        rule_spans = rules.rule_spans(text)
    except Exception:
        rule_spans = []
    try:
        first_spans = assembly.resolve_spans(text, rule_spans, model_spans)
    except Exception:
        first_spans = []
    extra_spans: list[rules.Span] = []
    try:
        if _should_audit(first_items, deadline):
            extra_spans = _audit_spans(text, payload, first_spans, deadline)
    except Exception:
        extra_spans = []
    try:
        return assembly.build_masked(text, first_spans + extra_spans)
    except Exception:
        return assembly.build_masked(text, rule_spans)


def main() -> int:
    text = ""
    try:
        payload = json.load(sys.stdin)
        task = json.loads(payload["input"])
        if task.get("task") == "unmask":
            answer = json.dumps(_unmask(task), ensure_ascii=False)
        else:
            text = task.get("text", "")
            answer = json.dumps(_mask(text, payload), ensure_ascii=False)
    except Exception:
        answer = json.dumps(
            {"masked_text": text, "replacements": []},
            ensure_ascii=False,
        )
    sys.stdout.write(json.dumps({"answer": answer}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
