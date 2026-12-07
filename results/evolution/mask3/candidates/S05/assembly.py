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

import rules
from rules import TOKEN_RE, Span

# Классы, где значение можно заменить точными regex-спанами того же класса.
STRUCTURAL_CLIP = {
    "EMAIL", "ПАСПОРТ", "СНИЛС", "ИНН", "КАРТА", "СЧЕТ", "ТЕЛЕФОН",
    "ДАТА_РОЖДЕНИЯ",
}

# Слова-маркеры, которые модель иногда включает в значение: их не маскируем.
SPLIT_MARKERS = {
    "ПАСПОРТ": {
        "номер", "серия", "паспорт", "паспорта", "паспортные", "данные",
        "гражданина", "рф",
    },
    "ТЕЛЕФОН": {
        "т", "тел", "телефон", "телефона", "моб", "мобильный", "факс",
        "связи", "звонок", "phone", "call", "сотовый", "рабочий",
    },
    "СНИЛС": {"снилс", "страховой", "страховое", "номер"},
    "ИНН": {"инн", "номер"},
    "КАРТА": {"карта", "карты", "карту", "номер"},
    "СЧЕТ": {
        "счет", "счёт", "счета", "счёта", "номер", "р/с",
        "расчетный", "расчётный",
    },
}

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


_NUM_DATE_RE = re.compile(
    r"\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{2,4}"
    r"|\d{4}\s*-\s*\d{2}\s*-\s*\d{2}"
)
_BIRTH_CUE_RE = re.compile(
    r"(?i)(?:дата\s+рождения|родил(?:ся|ась|ись)|г\s*\.\s*р\s*\.?|"
    r"д\s*\.\s*р\s*\.?|(?<![А-Яа-яЁё])др(?![А-Яа-яЁё])|года\s+рождения|рождени[еяию])"
)
_NONBIRTH_BEFORE_RE = re.compile(
    r"(?i)(?:приобрет\w*|куплен\w*|продан\w*|выдан[аоы]?|составлен[ао]?|"
    r"подписан[ао]?|заключ\w*|оплачен[ао]?|доставлен[ао]?|доставит|"
    r"отправлен[ао]?|сформирован[ао]?|ознакомлен[ао]?|в\s+архиве\s+с|"
    r"брак\s+зарегистрирован|пропуск\w*|привез[её]т|дата\s*:|date\s*:|"
    r"на\s+уч[её]те|уч[её]т\w*|госпитализац\w*|госпитализирован\w*|"
    r"стаж\w*|дата\s+выдачи)"
)
_DOB_LEAD = {
    "дата", "рождения", "родился", "родилась", "родились", "др", "г", "д", "р",
}
_COMMON_FOLLOW = {
    "в", "во", "на", "такой", "такая", "такое", "такие", "стоит", "стоят",
    "ударил", "ударила", "ударило", "наступил", "наступила", "цветёт",
    "цветет", "расцвела", "закончился", "кончилась", "крепчает", "слабеет",
}
# Для слова с заглавной буквы предлоги «в/на» слишком часты в соседстве с
# настоящими фамилиями («наблюдение у специалиста в центре»), поэтому их не берём.
_WEATHER_FOLLOW = _COMMON_FOLLOW - {"в", "во", "на"}
_FEMININE_WORD_RE = re.compile(r"[ая]$", re.IGNORECASE)
_SURNAME_PATRONYMIC_SUFFIX_RE = re.compile(
    r"(?i)(?:ов|ев|ёв|ин|ын|ск|цк|ова|ева|ёва|ина|ына|ская|цкая|"
    r"овна|евна|ёвна|ична|инична)$"
)
_PERSON_PREPOSITIONS = {"у", "от", "к", "ко", "с", "со", "о", "об", "для"}
_SENTENCE_PUNCT = ".!?;:—–-"
_EPONYM_PREFIX_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁёA-Za-z-])(?:им|имени|памятник\w*|стих\w*|поэм\w*|"
    r"картин\w*|центр\w*|больниц\w*|поликлиник\w*|институт\w*|университет\w*|"
    r"улиц\w*|площад\w*|проспект\w*|набережн\w*|переул\w*|шоссе|проезд\w*|"
    r"бульвар\w*|алле\w*|тракт\w*|угл\w*|угол\w*|перекрыл\w*|перекрыт\w*)"
    r"\s*(?:[.,]\s*)?$"
)
_ADDR_CUE_RE = re.compile(
    r"(?i)(?:адрес\w*|доставк\w*|прожива\w*|зарегистр\w*|прописк\w*|"
    r"прописан\w*|получател\w*|отправ\w*|курьер\w*|привез\w*|доехать|"
    r"добраться|местожит\w*|место\s+жит\w*)"
)
_STREET_HINT_RE = re.compile(
    r"(?i)\b(?:ул|улиц\w*|пр|просп\w*|пер|переул\w*|наб|набережн\w*|шоссе|"
    r"пл|площад\w*|проезд\w*|бульвар\w*|туп\w*|мкр|микрорайон\w*|алл\w*|"
    r"тракт\w*)\b|\bд\s*\.\s*\d|\bдом\s+№?\s*\d"
)
_CITY_WITH_G_RE = re.compile(r"^\s*г\s*\.?\s*([А-ЯЁ][\w-]*)\s*$")
_CITY_TOKEN_RE = re.compile(r"^[А-ЯЁA-Z][\w-]*$")


def _trim_ws_punct(text: str, start: int, end: int) -> tuple[int, int]:
    start, end = _trim_ws(text, start, end)
    while start < end and text[start] in _PUNCT_STRIP:
        start += 1
    while end > start and text[end - 1] in _PUNCT_STRIP:
        end -= 1
    return start, end


def _split_structural(text: str, span: Span) -> list[Span]:
    """Убрать слова-маркеры из значения и разрезать спаны по ним."""
    markers = SPLIT_MARKERS.get(span.label)
    if not markers:
        return [span]
    tokens = list(TOKEN_RE.finditer(text, span.start, span.end))
    segments: list[list[int]] = []
    current: list[int] | None = None
    for token in tokens:
        key = token.group().lower().replace("ё", "е")
        if key in markers:
            if current is not None:
                segments.append(current)
                current = None
            continue
        if current is None:
            current = [token.start(), token.end()]
        else:
            current[1] = token.end()
    if current is not None:
        segments.append(current)
    out: list[Span] = []
    for start, end in segments:
        if span.label == "ТЕЛЕФОН":
            while start > span.start and text[start - 1] in "+(":
                start -= 1
        start, end = _trim_ws_punct(text, start, end)
        if end > start and any(char.isdigit() for char in text[start:end]):
            out.append(Span(start, end, span.label, span.priority, span.source))
    return out


_TD_OPEN_RE = re.compile(r"<\s*td\b", re.IGNORECASE)
_TD_CLOSE_RE = re.compile(r"<\s*/\s*td\s*>", re.IGNORECASE)


def _inside_td(text: str, start: int, end: int) -> bool:
    left = text[max(0, start - 60):start]
    opens = list(_TD_OPEN_RE.finditer(left))
    if not opens:
        return False
    closes = list(_TD_CLOSE_RE.finditer(left))
    if closes and closes[-1].start() > opens[-1].start():
        return False
    return _TD_CLOSE_RE.search(text, end, min(len(text), end + 40)) is not None


def _row_pipe_propusk(text: str, start: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end]
    if "|" not in line:
        return False
    if "пропуск" not in line.lower():
        return False
    return not _BIRTH_CUE_RE.search(line)


def _has_nonbirth_before(text: str, start: int) -> bool:
    left = text[max(0, start - 30):start]
    if _BIRTH_CUE_RE.search(left):
        return False
    return bool(_NONBIRTH_BEFORE_RE.search(left))


def _trim_leading_dob(text: str, start: int, end: int) -> tuple[int, int]:
    while True:
        first = next(TOKEN_RE.finditer(text, start, end), None)
        if first is None or first.group().lower().replace("ё", "е") not in _DOB_LEAD:
            break
        following = next(TOKEN_RE.finditer(text, first.end(), end), None)
        if following is None:
            break
        start = following.start()
    return start, end


def _trim_trailing_dob(text: str, start: int, end: int) -> tuple[int, int]:
    tokens = list(TOKEN_RE.finditer(text, start, end))
    if len(tokens) >= 2:
        last = tokens[-1]
        if last.group().lower().replace("ё", "е") == "рождения":
            end = last.start()
    return start, end


def _clean_dob(text: str, span: Span) -> list[Span]:
    raw = text[span.start:span.end]
    numeric = _NUM_DATE_RE.search(raw)
    if numeric is not None:
        start = span.start + numeric.start()
        end = span.start + numeric.end()
        if not _inside_td(text, start, end):
            if _has_nonbirth_before(text, start) or _row_pipe_propusk(text, start):
                return []
        return [Span(start, end, span.label, span.priority, span.source)]
    start, end = _trim_leading_dob(text, span.start, span.end)
    start, end = _trim_trailing_dob(text, start, end)
    start, end = _trim_ws_punct(text, start, end)
    if end <= start or not any(char.isalpha() for char in text[start:end]):
        return []
    if _row_pipe_propusk(text, start):
        return []
    return [Span(start, end, span.label, span.priority, span.source)]


def _clean_address(text: str, span: Span) -> list[Span]:
    raw = text[span.start:span.end]
    city_with_g = _CITY_WITH_G_RE.match(raw)
    if city_with_g is not None:
        city = city_with_g.group(1)
        start = span.start + raw.find(city)
        end = start + len(city)
        context = text[max(0, span.start - 100):min(len(text), span.end + 100)]
        if not _ADDR_CUE_RE.search(context) and not _STREET_HINT_RE.search(context):
            return []
        return [Span(start, end, span.label, span.priority, span.source)]
    stripped = raw.strip()
    if _CITY_TOKEN_RE.match(stripped) and len(stripped) < 40:
        before = text[max(0, span.start - 4):span.start]
        if re.search(r"(?i)г\s*\.\s*$", before):
            context = text[max(0, span.start - 100):min(len(text), span.end + 100)]
            if not _ADDR_CUE_RE.search(context) and not _STREET_HINT_RE.search(context):
                return []
    return [span]


def _clean_fio(text: str, span: Span) -> list[Span]:
    tokens = list(TOKEN_RE.finditer(text, span.start, span.end))
    if not tokens:
        return []
    prefix = text[max(0, span.start - 40):span.start]
    if _EPONYM_PREFIX_RE.search(prefix):
        return []
    if len(tokens) == 1:
        token = tokens[0]
        value = token.group()
        after = text[token.end():min(len(text), token.end() + 40)]
        if after.startswith("-"):
            following = next(
                TOKEN_RE.finditer(text, token.end() + 1, min(len(text), token.end() + 20)),
                None,
            )
            if following is not None and following.group()[:1].islower():
                return []
        nxt = next(
            TOKEN_RE.finditer(text, token.end(), min(len(text), token.end() + 40)),
            None,
        )
        nxt_low = nxt.group().lower().replace("ё", "е") if nxt is not None else ""
        if value[:1].islower() and nxt_low in _COMMON_FOLLOW:
            return []
        if value[:1].isupper() and nxt_low in _WEATHER_FOLLOW:
            return []
        if value[:1].isupper() and nxt_low in {"в", "во", "на"}:
            gap = text[token.end():nxt.start()] if nxt is not None else ""
            feminine_noun = (
                _FEMININE_WORD_RE.search(value) is not None
                and _SURNAME_PATRONYMIC_SUFFIX_RE.search(value) is None
            )
            if feminine_noun and not any(char in _SENTENCE_PUNCT for char in gap):
                previous = list(
                    TOKEN_RE.finditer(text, max(0, token.start() - 50), token.start())
                )
                if previous:
                    prev = previous[-1].group()
                    prev_low = prev.lower().replace("ё", "е")
                    if not prev[:1].isupper() and prev_low not in _PERSON_PREPOSITIONS:
                        return []
    return [span]


def prepare_model_spans(text: str, spans: list[Span]) -> list[Span]:
    """Очистить спаны модели: маркеры, границы, контекстные ловушки."""
    out: list[Span] = []
    for span in spans:
        if span.label in {"СНИЛС", "КАРТА", "ИНН", "СЧЕТ", "ТЕЛЕФОН"} and (
            rules.suppress_structural_span(text, span.label, span.start, span.end)
        ):
            continue
        if span.label == "ПАСПОРТ" and rules._passport_blank_form(text, span.start):
            continue
        if span.label == "ДАТА_РОЖДЕНИЯ":
            out.extend(_clean_dob(text, span))
        elif span.label == "АДРЕС":
            out.extend(_clean_address(text, span))
        elif span.label == "ФИО":
            out.extend(_clean_fio(text, span))
        elif span.label in SPLIT_MARKERS:
            out.extend(_split_structural(text, span))
        else:
            out.append(span)
    return out


def _replace_with_rules(text: str, span: Span, rule_spans: list[Span]) -> list[Span]:
    """Для структурного класса regex-спан уточняет границы модели, если покрывает все цифры.

    Иначе (номер с нестандартными разделителями, который регулярка разрезала)
    сохраняем и спан модели, чтобы не потерять цифры; слияние сделает resolve.
    """
    if span.label not in STRUCTURAL_CLIP:
        return [span]
    overlapping = [
        rule for rule in rule_spans
        if rule.label == span.label and rule.start < span.end and span.start < rule.end
    ]
    if not overlapping:
        return [span]
    if span.label == "EMAIL":
        return overlapping
    digits = [index for index in range(span.start, span.end) if text[index].isdigit()]
    covered = bool(digits) and all(
        any(rule.start <= index < rule.end for rule in overlapping) for index in digits
    )
    if covered:
        return overlapping
    return overlapping + [span]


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


# «Улица Набережная» — имя собственное, хотя оба слова есть в стоп-листе.
_STOPWORD_NAME_EXCEPTIONS = {"набережная"}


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
            if any(
                token[:1].isupper()
                and token.lower().replace("ё", "е") in _STOPWORD_NAME_EXCEPTIONS
                for token in token_texts
            ):
                out.append(span)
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


def assemble(text: str, rule_spans: list[Span], model_spans: list[Span]) -> dict:
    tokens = _tokens(text)
    starts = [token[0] for token in tokens]
    clipped: list[Span] = []
    for span in prepare_model_spans(text, model_spans):
        for replacement in _replace_with_rules(text, span, rule_spans):
            start, end = _snap_to_tokens(
                text, tokens, starts, replacement.start, replacement.end
            )
            start, end = _trim_ws(text, start, end)
            if end > start:
                clipped.append(
                    Span(start, end, replacement.label, replacement.priority,
                         replacement.source)
                )
    snapped_rules: list[Span] = []
    for span in rule_spans:
        start, end = _snap_to_tokens(text, tokens, starts, span.start, span.end)
        start, end = _trim_ws(text, start, end)
        if end > start:
            snapped_rules.append(Span(start, end, span.label, span.priority, span.source))
    resolved = _resolve_overlaps(snapped_rules + clipped)
    resolved = _drop_stopword_only(text, resolved, tokens)
    return build_masked(text, resolved)
