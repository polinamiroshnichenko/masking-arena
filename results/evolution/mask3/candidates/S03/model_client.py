"""Клиент внутреннего OpenAI-совместимого gateway. Только стандартная библиотека.

Один корректный ответ на пример: повторы выполняются только при технической ошибке
(сеть, HTTP, пустой или неразбираемый ответ), всегда с тем же входом и настройками.
Общий дедлайн не даёт повторам выйти за 120 с на пример.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_ATTEMPTS = 5
PAUSE_SECONDS = 2.0


class ModelError(Exception):
    """Техническая ошибка модельного запроса."""


def _request_once(url: str, model: str, messages: list[dict], timeout: float) -> str:
    body = json.dumps(
        {"model": model, "messages": messages},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8", errors="backslashreplace")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        raise ModelError(f"transport: {exc}") from exc
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ModelError("response too large")
    try:
        payload = json.loads(raw)
        content = payload["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise ModelError(f"bad envelope: {exc}") from exc
    if not isinstance(content, str) or not content.strip():
        raise ModelError("empty content")
    return content


def collect_items(
    *,
    model: str,
    base_url: str,
    timeout: float,
    messages: list[dict],
    deadline: float,
    parse,
) -> list:
    """Вернуть полный разбор ответа либо спасённые элементы обрезанного JSON.

    `parse(content) -> (items, complete)`. Как только получен полный JSON-массив
    (или объект с массивом), работа прекращается: корректный ответ не повторяется.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    salvaged: list = []
    for attempt in range(MAX_ATTEMPTS):
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            break
        wait = min(max(float(timeout), 1.0), max(remaining - 0.5, 1.0))
        try:
            content = _request_once(url, model, messages, wait)
        except ModelError:
            content = ""
        if content:
            items, complete = parse(content)
            if complete:
                return items
            if items:
                salvaged = items
        if attempt + 1 < MAX_ATTEMPTS:
            remaining = deadline - time.monotonic()
            if remaining <= PAUSE_SECONDS + 0.5:
                break
            time.sleep(PAUSE_SECONDS)
    return salvaged
