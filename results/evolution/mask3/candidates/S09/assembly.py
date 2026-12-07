"""Валидация и сборка маски: точные вхождения, слияние с regex-слоем, round-trip.

Модель возвращает только подстроки и классы. Программа проверяет, что каждая
подстрока действительно встречается в исходном тексте (с мягким допуском на
пробелы, ё/е, кавычки и тире), отбрасывает пересечения и служебные обрывки,
сливает с regex-слоем по приоритету и строит masked_text/replacements строго
по контракту метрики.
"""
from __future__ import annotations

import bisect
import re

from rules import TOKEN_RE, Span

STRUCTURAL_CLIP = {"EMAIL", "ПАСПОРТ", "СНИЛС", "ИНН", "КАРТА", "СЧЕТ"}

STOPWORDS = {
    "г", "город", "ул", "улица", "д", "дом", "кв", "квартира", "корп", "корпус",
    "стр", "строение", "оф", "офис", "серия", "серии", "серию", "номер", "паспорт",
    "паспорта", "паспортные", "данные", "тел", "телефон", "моб", "мобильный",
    "факс", "им", "имени", "обл", "область", "край", "респ", "республика", "район",
    "р", "с", "п", "пос", "поселок", "дер", "деревня", "ст", "станица", "х", "хутор",
    "пр", "пр-т", "проспект", "пер", "переулок", "ш", "шоссе", "бульвар", "пл",
    "площадь", "наб", "набережная", "проезд", "мкр", "микрорайон", "гражданин",
    "гражданка", "фамилия", "имя", "отчество", "дата", "рождения", "родился",
    "родилась", "инн", "снилс", "карта", "счет", "счёт", "документ",
}

_PUNCT_STRIP = " \t\r\n \"'«»„“”(),;:.!?[]{}"

_FUZZY_REPLACEMENTS = {
    "е": "[еёЕЁ]", "ё": "[еёЕЁ]", "Е": "[еёЕЁ]", "Ё": "[еёЕЁ]",
    "-": r"\s*[-‑–—−]\s*", "‑": r"\s*[-‑–—−]\s*", "–": r"\s*[-‑–—−]\s*",
    "—": r"\s*[-‑–—−]\s*", "−": r"\s*[-‑–—−]\s*",
    ".": r"\s*\.\s*", "@": r"\s*@\s*",
    '"': '["«»„“”]', "«": '["«»„“”]', "»": '["«»„“”]', "„": '["«»„“”]',
    "“": '["«»„“”]', "”": '["«»„“”]', "'": "['’‘]", "’": "['’‘]", "‘": "['’‘]",
    "№": "[№#]",
}


def _tokens(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def _snap_to_tokens(
    text: str,
    tokens: list[tuple[int, int]],
    starts: list[int],
    start: int,
    end: int,
) -> tuple[int, int]:
    """Расширить границы до целых токенов, если граница разрезает токен."""
    index = bisect.bisect_right(starts, start) - 1
    if index >= 0 and tokens[index][0] < start < tokens[index][1]:
        start = tokens[index][0]
    index = bisect.bisect_left(starts, end) - 1
    if index >= 0 and tokens[index][0] < end < tokens[index][1]:
        end = tokens[index][1]
    return start, end


def _trim_ws(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _occurrences(haystack: str, needle: str, cap: int = 1000) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not needle:
        return out
    pos = haystack.find(needle)
    while pos != -1 and len(out) < cap:
        out.append((pos, pos + len(needle)))
        pos = haystack.find(needle, pos + 1)
    return out


def _fuzzy_occurrences(haystack: str, needle: str, cap: int = 1000) -> list[tuple[int, int]]:
    parts: list[str] = []
    pending_space = False
    for char in needle:
        if char.isspace():
            pending_space = True
            continue
        if pending_space:
            parts.append(r"\s+")
            pending_space = False
        replacement = _FUZZY_REPLACEMENTS.get(char)
        parts.append(replacement if replacement is not None else re.escape(char))
    if pending_space:
        parts.append(r"\s+")
    if not parts:
        return []
    pattern = re.compile("".join(parts), re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(haystack)][:cap]


def _variants(value: str) -> list[str]:
    out: list[str] = []
    for candidate in (
        value,
        value.strip(),
        value.strip().strip(_PUNCT_STRIP),
    ):
        if candidate and candidate not in out:
            out.append(candidate)
    return out


def locate_model_spans(text: str, items: list[dict]) -> list[Span]:
    """Найти каждое возвращённое моделью вхождение; дубликаты значений — по порядку."""
    spans: list[Span] = []
    cursor = 0
    used: list[tuple[int, int]] = []
    for item in items:
        raw = item.get("text", "")
        if not isinstance(raw, str) or len(raw.strip()) < 2:
            continue
        if not any(char.isalnum() for char in raw):
            continue
        chosen = None
        for variant in _variants(raw):
            candidates = _occurrences(text, variant)
            if not candidates:
                candidates = _fuzzy_occurrences(text, variant)
            if not candidates:
                continue
            for start, end in candidates:
                if start >= cursor:
                    chosen = (start, end)
                    break
            if chosen is None:
                for start, end in candidates:
                    if not any(
                        start < used_end and used_start < end
                        for used_start, used_end in used
                    ):
                        chosen = (start, end)
                        break
            if chosen is not None:
                break
        if chosen is None:
            continue
        used.append(chosen)
        cursor = max(cursor, chosen[1])
        spans.append(Span(chosen[0], chosen[1], item["label"], 30, "model"))
    return spans


def _clip_to_rules(span: Span, rules: list[Span]) -> Span:
    if span.label not in STRUCTURAL_CLIP:
        return span
    contained = [
        rule for rule in rules
        if rule.label == span.label and span.start <= rule.start and rule.end <= span.end
    ]
    if not contained:
        return span
    start = min(rule.start for rule in contained)
    end = max(rule.end for rule in contained)
    if start > span.start or end < span.end:
        return Span(start, end, span.label, 31, "model")
    return span


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Слить пересечения одного класса; при разных классах победить приоритет."""
    ordered = sorted(spans, key=lambda span: (span.start, -span.priority, -(span.end - span.start)))
    result: list[Span] = []
    for span in ordered:
        conflicts = [
            index for index, kept in enumerate(result)
            if span.start < kept.end and kept.start < span.end
        ]
        if not conflicts:
            result.append(span)
            continue
        conflict_labels = {result[index].label for index in conflicts}
        if conflict_labels == {span.label}:
            start = min([span.start] + [result[index].start for index in conflicts])
            end = max([span.end] + [result[index].end for index in conflicts])
            priority = max([span.priority] + [result[index].priority for index in conflicts])
            for index in sorted(conflicts, reverse=True):
                result.pop(index)
            result.append(Span(start, end, span.label, priority, "merged"))
        elif span.priority > max(result[index].priority for index in conflicts):
            for index in sorted(conflicts, reverse=True):
                result.pop(index)
            result.append(span)
    result.sort(key=lambda span: (span.start, span.end))
    return result


def _token_texts(text: str, tokens: list[tuple[int, int]], start: int, end: int) -> list[str]:
    return [text[a:b] for a, b in tokens if a >= start and b <= end]


def _drop_stopword_only(
    text: str,
    spans: list[Span],
    tokens: list[tuple[int, int]],
) -> list[Span]:
    out: list[Span] = []
    for span in spans:
        token_texts = _token_texts(text, tokens, span.start, span.end)
        if not token_texts:
            continue
        if all(token.lower().replace("ё", "е") in STOPWORDS for token in token_texts):
            continue
        out.append(span)
    return out


def build_masked(text: str, spans: list[Span]) -> dict:
    counters: dict[str, int] = {}
    output: list[str] = []
    replacements: list[dict] = []
    position = 0
    for span in sorted(spans, key=lambda item: (item.start, item.end)):
        if span.start < position:
            continue
        counters[span.label] = counters.get(span.label, 0) + 1
        placeholder = f"[{span.label}_{counters[span.label]}]"
        output.append(text[position:span.start])
        output.append(placeholder)
        replacements.append({"placeholder": placeholder, "original": text[span.start:span.end]})
        position = span.end
    output.append(text[position:])
    return {"masked_text": "".join(output), "replacements": replacements}


def snap_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Расширить границы до целых токенов и убрать пробелы по краям."""
    tokens = _tokens(text)
    starts = [token[0] for token in tokens]
    start, end = _snap_to_tokens(text, tokens, starts, start, end)
    return _trim_ws(text, start, end)


def is_service_span(text: str, start: int, end: int) -> bool:
    """True, если в интервале нет токенов или все они — служебные слова."""
    tokens = _tokens(text)
    token_texts = _token_texts(text, tokens, start, end)
    if not token_texts:
        return True
    return all(token.lower().replace("ё", "е") in STOPWORDS for token in token_texts)


def resolve_spans(text: str, rule_spans: list[Span], model_spans: list[Span]) -> list[Span]:
    """Слить модельные и regex-спаны в итоговые непересекающиеся интервалы."""
    tokens = _tokens(text)
    starts = [token[0] for token in tokens]
    clipped: list[Span] = []
    for span in model_spans:
        span = _clip_to_rules(span, rule_spans)
        start, end = _snap_to_tokens(text, tokens, starts, span.start, span.end)
        start, end = _trim_ws(text, start, end)
        if end > start:
            clipped.append(Span(start, end, span.label, span.priority, span.source))
    snapped_rules: list[Span] = []
    for span in rule_spans:
        start, end = _snap_to_tokens(text, tokens, starts, span.start, span.end)
        start, end = _trim_ws(text, start, end)
        if end > start:
            snapped_rules.append(Span(start, end, span.label, span.priority, span.source))
    resolved = _resolve_overlaps(snapped_rules + clipped)
    resolved = _drop_stopword_only(text, resolved, tokens)
    return resolved


def assemble(text: str, rule_spans: list[Span], model_spans: list[Span]) -> dict:
    return build_masked(text, resolve_spans(text, rule_spans, model_spans))
