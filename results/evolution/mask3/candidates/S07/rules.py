"""Компактный regex-слой для структурных классов ПДн.

Слой не заменяет модель, а гарантирует покрытие форматных классов при пропусках
модели: телефоны, email (включая «собака»/[at]/[dot]), СНИЛС, ИНН, карта, счёт,
паспорт (серия/номер) и дата рождения с явным контекстом. Классы ФИО и АДРЕС
оставлены модели: их нельзя надёжно покрыть регулярками без роста ложных срабатываний.
Приоритеты разрешают пересечения: более специфичный класс побеждает.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SEP = r"[\s -]"


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    priority: int = 30
    source: str = "model"


TOKEN_RE = re.compile(r"[^\W_]+")
_DATE_LIKE_RE = re.compile(r"(?<!\d)\d{1,4}[./-]\d{1,2}[./-]\d{2,4}(?!\d)")

# Горизонтальные пробелы: обфускация e-mail не должна склеиваться через перевод строки.
_HSPACE = r"[ \t ]"

# Голый разделитель ('.', '@') в обычной записи идёт вплотную; пробелы допускаются
# только вокруг [dot]/[at]/(dot)/(at)/«точка»/«собака» и в разряженной ASCII-записи.
_EMAIL_RE = re.compile(
    r"(?<![\w.+-])"
    r"[A-Za-zА-Яа-яЁё0-9!#$%&'*+/=?^_`{|}~-]+"
    r"(?:"
    r"\.[A-Za-zА-Яа-яЁё0-9!#$%&'*+/=?^_`{|}~-]+"
    r"|" + _HSPACE + r"*\[\s*dot\s*\]" + _HSPACE + r"*[A-Za-zА-Яа-яЁё0-9]+"
    r"|" + _HSPACE + r"*\(\s*dot\s*\)" + _HSPACE + r"*[A-Za-zА-Яа-яЁё0-9]+"
    r"|" + _HSPACE + r"+точка" + _HSPACE + r"+[A-Za-zА-Яа-яЁё0-9]+"
    r"|" + _HSPACE + r"+\." + _HSPACE + r"*(?-i:[a-z0-9-]{1,24})"
    r"|\." + _HSPACE + r"+(?-i:[a-z0-9-]{1,24})"
    r")*"
    r"(?:"
    r"" + _HSPACE + r"*@" + _HSPACE + r"*"
    r"|" + _HSPACE + r"*\[\s*at\s*\]" + _HSPACE + r"*"
    r"|" + _HSPACE + r"*\(\s*at\s*\)" + _HSPACE + r"*"
    r"|" + _HSPACE + r"+собака" + _HSPACE + r"+"
    r")"
    r"[A-Za-zА-Яа-яЁё0-9-]+"
    r"(?:"
    r"\.[A-Za-zА-Яа-яЁё0-9-]+"
    r"|" + _HSPACE + r"*\[\s*dot\s*\]" + _HSPACE + r"*[A-Za-zА-Яа-яЁё0-9-]+"
    r"|" + _HSPACE + r"*\(\s*dot\s*\)" + _HSPACE + r"*[A-Za-zА-Яа-яЁё0-9-]+"
    r"|" + _HSPACE + r"+точка" + _HSPACE + r"+[A-Za-zА-Яа-яЁё0-9-]+"
    r"|" + _HSPACE + r"+\." + _HSPACE + r"*(?-i:[a-z0-9-]{2,24})"
    r"|\." + _HSPACE + r"+(?-i:[a-z0-9-]{2,24})"
    r")+"
    r"(?![\w-])",
    re.IGNORECASE,
)

# +7/8 и десять цифр; допускает пробелы, дефисы и скобки между любыми цифрами.
_PHONE_RU_RE = re.compile(
    r"(?<![\d+])(?:\+7|8)" + SEP + r"*(?:\d" + SEP + r"*){10}(?!\d)"
)
# Международный формат: код страны и 8-12 цифр с разделителями.
_PHONE_INTL_RE = re.compile(
    r"(?<![\d+])\+\d{1,3}(?:" + SEP + r"*\d){8,12}(?!\d)"
)
# 10 цифр, сгруппированные как 3-3-2-2 (городской номер без кода страны).
_PHONE_GROUPED_RE = re.compile(
    r"(?<!\d)\d{3}" + SEP + r"\d{3}" + SEP + r"\d{2}" + SEP + r"\d{2}(?!\d)"
)
# 10 цифр подряд, мобильный без кода страны.
_PHONE_MOBILE_RE = re.compile(r"(?<!\d)9\d{9}(?!\d)")
# Номер после явного телефонного слова (покрывает нестандартные форматы).
_PHONE_CTX_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])(?:тел(?:ефон)?|моб(?:ильный)?|связ[ьи]|звон(?:ите|ок)?|факс|phone|call)"
    r"[^\d\n]{0,15}?(\+?\d[\d\s \-()]{7,18}\d)"
)

_SNILS_SEP_RE = re.compile(
    r"(?<!\d)\d{3}[\s. -]\d{3}[\s. -]\d{3}[\s. -]\d{2}(?!\d)"
)
_SNILS_CONT_RE = re.compile(r"(?<!\d)(?!7|8)\d{11}(?!\d)")

_INN_CTX_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё0-9])(?:инн|индивидуальный\s+налоговый\s+номер)(?![А-Яа-яЁё0-9])"
    r"[^\d\n]{0,25}?((?:\d" + SEP + r"?){12}|(?:\d" + SEP + r"?){10})(?!\d)"
)
# Без ключевого слова ИНН берём только слитную запись: разряженные 12-значные
# последовательности часто оказываются номерами карт/счетов/заказов. Записи
# с разделителями рядом со словом «ИНН» покрывает _INN_CTX_RE.
_INN12_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")

_CARD_SEP_RE = re.compile(
    r"(?<!\d)\d{4}" + SEP + r"\d{4}" + SEP + r"\d{4}" + SEP + r"\d{4}(?!\d)"
)
_CARD_CONT_RE = re.compile(r"(?<!\d)\d{16}(?!\d)")

_ACCOUNT_RE = re.compile(r"(?<!\d)408(?:\d" + SEP + r"?){17}(?!\d)")

_PASSPORT_CUE_RE = re.compile(r"(?i)(?<![А-Яа-яЁё])паспорт[а-яё]*(?![А-Яа-яЁё])")
_SERIES_CUE_RE = re.compile(r"(?i)(?<![А-Яа-яЁё])сери[яию](?![А-Яа-яЁё])")
_NUMBER_CUE_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])(?:номер|№)\s*[:№]?\s*(\d{6})(?!\d)"
)
_NUM_GROUP_RE = re.compile(
    r"(?<!\d)(\d{10}|\d{6}|\d{2}[\s -]{1,4}\d{2}|\d{4})(?!\d)"
)

_DOB_NUM_AFTER_CUE_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])(?:дата\s+рождения|родил(?:ся|ась|ись)|г\.\s*р\.|д\.\s*р\.)"
    r"(?![А-Яа-яЁё])[^\n]{0,30}?"
    r"(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}-\d{2}-\d{2})(?!\d)"
)
_DOB_NUM_BEFORE_CUE_RE = re.compile(
    r"(?<!\d)(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}-\d{2}-\d{2})"
    r"\s*(?:г\.?\s*р\.|года\s+рождения)(?![\w])",
    re.IGNORECASE,
)
_DOB_WORDS_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])(?:дата\s+рождения|родил(?:ся|ась|ись)|г\.\s*р\.|д\.\s*р\.)"
    r"(?![А-Яа-яЁё])[^\n]{0,20}?((?:[а-яё]+\s+){2,8}года)"
)


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _add(text: str, out: list[Span], start: int, end: int, label: str, priority: int) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        out.append(Span(start, end, label, priority, "rule"))


def _is_date_component(text: str, start: int, end: int) -> bool:
    for match in _DATE_LIKE_RE.finditer(text, max(0, start - 10), min(len(text), end + 10)):
        if match.start() <= start and end <= match.end():
            return True
    return False


def _preceded_by_spaced_digits(text: str, start: int) -> bool:
    left = text[max(0, start - 12):start]
    return bool(re.search(r"\d[\s -]*\d[\s -]+$", left))


def _email_spans(text: str, out: list[Span]) -> None:
    for match in _EMAIL_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "EMAIL", 95)


def _phone_spans(text: str, out: list[Span]) -> None:
    for match in _PHONE_RU_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 62)
    for match in _PHONE_INTL_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 62)
    for match in _PHONE_GROUPED_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 60)
    for match in _PHONE_MOBILE_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 58)
    for match in _PHONE_CTX_RE.finditer(text):
        value = match.group(1)
        count = len(_digits(value))
        if 7 <= count <= 15 and not _is_date_component(text, match.start(1), match.end(1)):
            _add(text, out, match.start(1), match.end(1), "ТЕЛЕФОН", 64)


def _snils_spans(text: str, out: list[Span]) -> None:
    for match in _SNILS_SEP_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "СНИЛС", 82)
    for match in _SNILS_CONT_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "СНИЛС", 80)


def _inn_spans(text: str, out: list[Span]) -> None:
    for match in _INN_CTX_RE.finditer(text):
        _add(text, out, match.start(1), match.end(1), "ИНН", 86)
    for match in _INN12_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "ИНН", 55)


def _card_spans(text: str, out: list[Span]) -> None:
    for match in _CARD_SEP_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "КАРТА", 78)
    for match in _CARD_CONT_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "КАРТА", 78)


def _account_spans(text: str, out: list[Span]) -> None:
    for match in _ACCOUNT_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "СЧЕТ", 80)


def _passport_spans(text: str, out: list[Span]) -> None:
    for cue in _PASSPORT_CUE_RE.finditer(text):
        window_end = min(len(text), cue.end() + 70)
        window = text[cue.end():window_end]
        groups = []
        for match in _NUM_GROUP_RE.finditer(window):
            start = cue.end() + match.start()
            end = cue.end() + match.end()
            groups.append((start, end, _digits(match.group(1))))
        ten = next(
            (g for g in groups if len(g[2]) == 10 and not _is_date_component(text, g[0], g[1])),
            None,
        )
        if ten:
            _add(text, out, ten[0], ten[1], "ПАСПОРТ", 88)
        six = next(
            (g for g in groups if len(g[2]) == 6 and not _is_date_component(text, g[0], g[1])),
            None,
        )
        if six:
            _add(text, out, six[0], six[1], "ПАСПОРТ", 88)
        for index, group in enumerate(groups):
            if len(group[2]) != 4 or _is_date_component(text, group[0], group[1]):
                continue
            following = groups[index + 1] if index + 1 < len(groups) else None
            has_number = following is not None and len(following[2]) == 6
            if has_number or not _preceded_by_spaced_digits(text, group[0]):
                _add(text, out, group[0], group[1], "ПАСПОРТ", 88)
                break
    for cue in _SERIES_CUE_RE.finditer(text):
        window_end = min(len(text), cue.end() + 20)
        match = _NUM_GROUP_RE.search(text, cue.end(), window_end)
        if (
            match
            and len(_digits(match.group(1))) == 4
            and not _is_date_component(text, match.start(1), match.end(1))
        ):
            _add(text, out, match.start(1), match.end(1), "ПАСПОРТ", 88)
    for cue in _SERIES_CUE_RE.finditer(text):
        for match in _NUMBER_CUE_RE.finditer(
            text, max(0, cue.start() - 80), min(len(text), cue.end() + 80)
        ):
            _add(text, out, match.start(1), match.end(1), "ПАСПОРТ", 86)


_DOB_LEADING_WORDS = {
    "родился", "родилась", "родились", "дата", "рождения", "г", "р", "д",
    "он", "она", "был", "была", "было", "в",
}


def _trim_leading_birth_words(text: str, start: int, end: int) -> tuple[int, int]:
    first = next(TOKEN_RE.finditer(text, start, end), None)
    if first is None or first.group().lower() not in _DOB_LEADING_WORDS:
        return start, end
    following = next(TOKEN_RE.finditer(text, first.end(), end), None)
    if following is not None and end - following.start() >= 10:
        return following.start(), end
    return start, end


def _dob_spans(text: str, out: list[Span]) -> None:
    for regex in (_DOB_NUM_AFTER_CUE_RE, _DOB_NUM_BEFORE_CUE_RE, _DOB_WORDS_RE):
        for match in regex.finditer(text):
            start, end = match.start(1), match.end(1)
            if regex is _DOB_WORDS_RE:
                start, end = _trim_leading_birth_words(text, start, end)
            _add(text, out, start, end, "ДАТА_РОЖДЕНИЯ", 72)


def rule_spans(text: str) -> list[Span]:
    out: list[Span] = []
    _email_spans(text, out)
    _phone_spans(text, out)
    _snils_spans(text, out)
    _inn_spans(text, out)
    _card_spans(text, out)
    _account_spans(text, out)
    _passport_spans(text, out)
    _dob_spans(text, out)
    return out
