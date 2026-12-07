"""Второй проход — аудит пропусков: компактный контекст и строгая проверка добавок.

Аудитор получает только пять классов, где у базового конвейера остаются пропуски.
Его ответ не заменяет первый проход, а дополняет его: программа принимает лишь
точные вхождения (точная подстрока), не пересекающиеся с уже замаскированным,
разумной длины, не состоящие только из служебных слов и с классом из разрешённого
набора. Один корректный ответ (включая []) не повторяется.
"""
from __future__ import annotations

import json

import assembly
from rules import Span

AUDIT_LABELS = frozenset({"ФИО", "АДРЕС", "ДАТА_РОЖДЕНИЯ", "ПАСПОРТ", "КАРТА"})
AUDIT_PRIORITY = 25
MIN_SPAN_CHARS = 2
MAX_SPAN_CHARS = 160
MAX_CONTEXT_FRAGMENTS = 40


def context_fragments(text: str, spans: list[Span]) -> list[dict]:
    """Компактный список уже найденного: значения и классы без повторов и позиций."""
    fragments: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for span in sorted(spans, key=lambda item: (item.start, item.end)):
        value = text[span.start:span.end]
        key = (value, span.label)
        if not value or key in seen:
            continue
        seen.add(key)
        fragments.append({"text": value, "label": span.label})
        if len(fragments) >= MAX_CONTEXT_FRAGMENTS:
            break
    return fragments


def build_user_message(text: str, fragments: list[dict]) -> str:
    listed = json.dumps(fragments, ensure_ascii=False, separators=(",", ":"))
    return (
        "Уже найдено и будет замаскировано (JSON-массив):\n"
        + listed
        + "\n\nТекст:\n"
        + text
    )


def _overlaps(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(start < other_end and other_start < end for other_start, other_end in intervals)


def _valid_raw(value: str) -> bool:
    if len(value) < MIN_SPAN_CHARS or len(value) > MAX_SPAN_CHARS:
        return False
    return any(char.isalnum() for char in value)


def locate_audit_spans(
    text: str,
    items: list[dict],
    taken: list[tuple[int, int]],
) -> list[Span]:
    """Найти дополнительные вхождения аудита, не пересекающиеся с первым проходом."""
    spans: list[Span] = []
    accepted: list[tuple[int, int]] = []
    for item in items:
        label = item.get("label")
        raw = item.get("text")
        if label not in AUDIT_LABELS or not isinstance(raw, str):
            continue
        value = raw.strip()
        if not _valid_raw(value):
            continue
        position = text.find(value)
        while position != -1:
            start, end = assembly.snap_span(text, position, position + len(value))
            if (
                end - start <= MAX_SPAN_CHARS
                and not _overlaps(start, end, taken)
                and not _overlaps(start, end, accepted)
                and not assembly.is_service_span(text, start, end)
            ):
                spans.append(Span(start, end, label, AUDIT_PRIORITY, "audit"))
                accepted.append((start, end))
                break
            position = text.find(value, position + 1)
    return spans
