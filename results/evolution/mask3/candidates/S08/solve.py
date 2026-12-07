"""LLM-ассистентное извлечение ПДн с программным построением маски.

stdin: JSON {"input": "<json-строка задачи>", "assets_dir": ..., "parameters": ...,
             "model": ..., "model_base_url": ..., "model_request_timeout": ...}
stdout: ровно {"answer": "<json-строка ответа>"}

Модель возвращает только подстроки с классами; программа проверяет вхождения,
дополняет regex-слоем структурные классы, сливает пересечения и строит
masked_text/replacements с точным round-trip. При технической ошибке модели или
неразбираемом ответе — до пяти повторов с тем же входом, затем regex-fallback.
"""
from __future__ import annotations

import json
import sys
import time

import assembly
import model_client
import parse_model
import prompt
import rules

MODEL_BUDGET_SECONDS = 100.0


def _unmask(task: dict) -> dict:
    reply = task.get("reply", "")
    mapping = task.get("mapping", {})
    if isinstance(reply, str) and isinstance(mapping, dict):
        for placeholder, value in sorted(mapping.items(), key=lambda item: -len(item[0])):
            if isinstance(placeholder, str) and isinstance(value, str):
                reply = reply.replace(placeholder, value)
    return {"text": reply}


def _model_items(text: str, payload: dict) -> list[dict]:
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
    messages = [
        {"role": "system", "content": prompt.SYSTEM_PROMPT},
        {"role": "user", "content": "Текст:\n" + text},
    ]
    deadline = time.monotonic() + MODEL_BUDGET_SECONDS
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


def _mask(text: str, payload: dict) -> dict:
    if not isinstance(text, str) or not text:
        return {"masked_text": text if isinstance(text, str) else "", "replacements": []}
    items = _model_items(text, payload)
    try:
        model_spans = assembly.locate_model_spans(text, items)
    except Exception:
        model_spans = []
    try:
        rule_spans = rules.rule_spans(text)
    except Exception:
        rule_spans = []
    try:
        return assembly.assemble(text, rule_spans, model_spans)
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
