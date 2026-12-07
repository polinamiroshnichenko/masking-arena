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

SEP = "[\\s\u00a0\u2010\u2011\u2012\u2013\u2014\u2015\u2212-]"
# Разделители внутри телефонного номера: пробелы, юникод-дефисы и скобки.
PHONE_SEP = "[\\s\u00a0\u2010\u2011\u2012\u2013\u2014\u2015\u2212()-]"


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
    r"(?<![\d+])(?:\+7|8)" + PHONE_SEP + r"*(?:\d" + PHONE_SEP + r"*){10}(?!\d)"
)
# Международный формат: код страны и 8-12 цифр с разделителями.
_PHONE_INTL_RE = re.compile(
    r"(?<![\d+])\+\d{1,3}(?:" + PHONE_SEP + r"*\d){8,12}(?!\d)"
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
    r"[^\d\n]{0,15}?(\+?\d[\d\s \u2010\u2011\u2012\u2013\u2014\u2015\u2212\-()]{7,18}\d)"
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
# Маскированная карта: «**** **** **** 1815», «7304 9162 **** 3909».
_CARD_MASKED_RE = re.compile(
    r"(?<![\w*])(?:\d{4}|\*{4})(?:[ \t ]+(?:\d{4}|\*{4})){3}(?![\w*])"
)

_ACCOUNT_RE = re.compile(r"(?<!\d)408(?:\d" + SEP + r"?){17}(?!\d)")

# ИНН после слова «реквизиты»: ровно 10 цифр, иначе это счёт/карта/номер.
_INN_REQUISITES_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])реквизит\w*\s*[:：]?\s*((?:\d" + SEP + r"?){10})(?!\d)"
)

# Международный почтовый трек вида QT847362915LM; паспортным его делает только
# соседнее слово «паспорт» (так размечено в реальных документах).
_TRACK_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{2}\d{9}[A-Z]{2})(?![A-Z0-9])")
_LATIN_SERIES_RE = re.compile(r"(?<![A-ZА-Я])([A-Z]{1,3}\s?\d{1,4})(?![A-ZА-Я0-9])")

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


# Контекст «чужого» номера: обращение, заявка, отправление, трек, бланк и т.п.
# Если рядом нет положительного маркера класса, номер не является ПДн.
_TRAP_NUMBER_CUE_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])(?:обращени\w*|заявк\w*|отправлени\w*|трек\w*|шпи|накладн\w*|"
    r"посылк\w*|груз\w*|заказ\w*|запис\w*|квитанц\w*|бланк\w*|извещени\w*|"
    r"сертификат\w*|pipeline|commit|sha|guid|build|билд\w*)"
)
# Для телефонов ловушки уже: «заказ/запись» часто вводят настоящий номер.
_PHONE_TRAP_CUE_RE = re.compile(
    r"(?i)(?:регистрационн\w*\s+номер|номер\s+обращени\w*|номер\s+отправлени\w*|"
    r"зарегистрирован\w*\s+под\s+номером|шпи|трек|pipeline|commit|sha|guid|"
    r"build|билд\w*|cdek)"
)
_POSITIVE_CUE_RE = {
    "СНИЛС": re.compile(r"(?i)(?:снилс|страхов\w*|полис\w*)"),
    "КАРТА": re.compile(r"(?i)(?:карт\w*)"),
    "ИНН": re.compile(r"(?i)(?:инн|налогов\w*)"),
    "СЧЕТ": re.compile(r"(?i)(?:счет|счёт|р/с|расчетн\w*|расчётн\w*)"),
    "ТЕЛЕФОН": re.compile(
        r"(?i)(?:тел\w*|моб\w*|факс|связ\w*|звон\w*|сотов\w*|phone|call)"
    ),
}
_BLANK_FORM_CUE_RE = re.compile(
    r"(?i)(?:бланк\w*|квитанц\w*|строгой\s+отч[её]тности|свидетельств\w*|о\s+рождении)"
)
_PASSPORT_WORD_RE = re.compile(r"(?i)паспорт\w*")
# Паспортные серии бывают латинскими: «IX 42».
_PASSPORT_LATIN_CUE_WINDOW = 45
# Городская часть адреса после «доставка/адрес/прописка/доехать».
_CITY_AFTER_CUE_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])"
    r"(?:доставк\w*|адрес\w*|прожива\w*|зарегистрир\w*|прописан\w*|доехать|добраться)"
    r"[^\n]{0,120}?(?:в|до|из)\s+г\s*\.\s*([А-ЯЁ][\w-]+)"
)
_ADDRESS_CITY_RE = re.compile(
    r"(?<![А-Яа-яЁё])(?i:адрес\w*)\s*[:：]?\s*[\(\[]?\s*(?:г\s*\.\s*)?([А-ЯЁ][\w-]+)"
)
_ADDRESS_CITY_G_RE = re.compile(
    r"(?<![А-Яа-яЁё])(?i:адрес\w*)\s*[:：]?\s*[^\n]{0,15}?г\s*\.\s*"
    r"([А-Яа-яЁё][\w-]+)"
)
_NON_ADDRESS_STREET_PREFIX_RE = re.compile(
    r"(?i)(?:в\s+районе|возле|около|рядом\s+с|недалеко\s+от|как\s+пройти|пройти\s+к)"
)
_STREET_KW = (
    r"(?:ул|улиц[а-яё]*|пр(?:-?т)?|просп[а-яё]*|пер|переул[а-яё]*|наб|"
    r"набережн[а-яё]*|ш|шоссе|пл|площад[а-яё]*|проезд[а-яё]*|бульвар[а-яё]*|"
    r"туп|тупик[а-яё]*|мкр|микрорайон[а-яё]*|алл|алле[а-яё]*|тракт[а-яё]*)"
)
_STREET_NAME = r"[А-Яа-яЁёA-Za-z][\w-]{2,}"
_STREET_NAME_CAP = r"[А-ЯЁA-Z][\w-]*"
_STREET_SEP = r"(?:\s*\.\s*|\s+)"
# Продолжение названия: после точки — любой регистр (OCR), через пробел — только
# имя собственное или слово-улица, иначе в адрес попадут «произошёл сбой».
_STREET_TAIL = (
    r"(?:\s*\.\s*" + _STREET_NAME
    + r"|\s+(?:" + _STREET_NAME_CAP + r"|проспект|проезд|переулок|бульвар|"
    r"шоссе|набережная|площадь|улица|тупик|аллея))"
)
_STREET_PHRASE_RE = re.compile(
    r"(?<![А-Яа-яЁёA-Za-z])" + _STREET_KW + _STREET_SEP + _STREET_NAME
    + r"(?:" + _STREET_TAIL + r"){0,3}"
)
_APARTMENT_RE = re.compile(
    r"(?i)(?<![А-Яа-яЁё])(?:квартир[а-яё]*|кв)\s*\.?\s*(?:№\s*)?\d+(?:/\d+)?[А-Яа-яA-Za-z]?"
)
_SECTION_RE = re.compile(r"(?i)(?<![А-Яа-яЁё])секци[яиюе]\s+[A-ZА-ЯЁ0-9](?![\w])")
_PIPE_LINE_RE = re.compile(r"^[ \t]*\|[^\n]*\|[ \t]*$", re.M)
_ROW_HINT_RE = re.compile(
    r"(?i)(?:" + _STREET_KW + r")\s*\.?\s+[А-ЯЁA-Z]|\bд\s*\.\s*\d|\bдом\s+№?\s*\d"
)
_ROW_REGION_RE = re.compile(
    r"(?i)(?:округ|област[ьи]|край|республик\w*|район\w*|\bг\.|город\w*)"
)


def _line_left(text: str, start: int, limit: int) -> str:
    line_start = text.rfind("\n", 0, start) + 1
    return text[max(line_start, start - limit):start]


def _blank_form_between(text: str, start: int, end: int) -> bool:
    """Между позициями есть бланк/квитанция/свидетельство и нет слова «паспорт»."""
    chunk = text[start:end]
    match = _BLANK_FORM_CUE_RE.search(chunk)
    if not match:
        return False
    return not _PASSPORT_WORD_RE.search(chunk[match.end():])


def suppress_structural_span(text: str, label: str, start: int, end: int) -> bool:
    """Номер в контексте чужого документа/отправления не является ПДн класса.

    Побеждает ближайший к номеру маркер: «ИНН 806…, номер извещения: 592…»
    не делает 592 ИНН, а «номер заявки 806…, тел. 592…» не отменяет телефон.
    """
    left = _line_left(text, start, 60)
    trap = _PHONE_TRAP_CUE_RE if label == "ТЕЛЕФОН" else _TRAP_NUMBER_CUE_RE
    trap_match = None
    for match in trap.finditer(left):
        trap_match = match
    if trap_match is None:
        return False
    positive = _POSITIVE_CUE_RE.get(label)
    if positive is not None:
        positive_match = None
        for match in positive.finditer(left):
            positive_match = match
        if positive_match is not None and positive_match.start() > trap_match.start():
            return False
    return True


def _passport_blank_form(text: str, start: int) -> bool:
    """Серия/номер относится к бланку, квитанции или свидетельству о рождении."""
    left = _line_left(text, start, 60)
    match = _BLANK_FORM_CUE_RE.search(left)
    if not match:
        return False
    return not _PASSPORT_WORD_RE.search(left[match.end():])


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


def _passport_trap_before(text: str, start: int) -> bool:
    """Перед номером стоит чужая сущность (заявка/извещение), а паспорт — до неё."""
    left = _line_left(text, start, 45)
    matches = list(_TRAP_NUMBER_CUE_RE.finditer(left))
    if not matches:
        return False
    return not _PASSPORT_WORD_RE.search(left[matches[-1].end():])


def _series_has_value(text: str, cue: re.Match) -> bool:
    """После слова «серия» есть 4-значная или латинская серия, а не произвольный номер."""
    window_end = min(len(text), cue.end() + 20)
    match = _NUM_GROUP_RE.search(text, cue.end(), window_end)
    if (
        match is not None
        and len(_digits(match.group(1))) == 4
        and not _is_date_component(text, match.start(1), match.end(1))
    ):
        return True
    latin_end = min(len(text), cue.end() + _PASSPORT_LATIN_CUE_WINDOW)
    return _LATIN_SERIES_RE.search(text, cue.end(), latin_end) is not None


def _email_spans(text: str, out: list[Span]) -> None:
    for match in _EMAIL_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "EMAIL", 95)


def _phone_spans(text: str, out: list[Span]) -> None:
    for match in _PHONE_RU_RE.finditer(text):
        if not suppress_structural_span(text, "ТЕЛЕФОН", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 62)
    for match in _PHONE_INTL_RE.finditer(text):
        if not suppress_structural_span(text, "ТЕЛЕФОН", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 62)
    for match in _PHONE_GROUPED_RE.finditer(text):
        if not suppress_structural_span(text, "ТЕЛЕФОН", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 60)
    for match in _PHONE_MOBILE_RE.finditer(text):
        if not suppress_structural_span(text, "ТЕЛЕФОН", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "ТЕЛЕФОН", 58)
    for match in _PHONE_CTX_RE.finditer(text):
        value = match.group(1)
        count = len(_digits(value))
        if 7 <= count <= 15 and not _is_date_component(text, match.start(1), match.end(1)):
            _add(text, out, match.start(1), match.end(1), "ТЕЛЕФОН", 64)


def _snils_spans(text: str, out: list[Span]) -> None:
    for match in _SNILS_SEP_RE.finditer(text):
        if not suppress_structural_span(text, "СНИЛС", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "СНИЛС", 82)
    for match in _SNILS_CONT_RE.finditer(text):
        if not suppress_structural_span(text, "СНИЛС", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "СНИЛС", 80)


def _is_zero_number(value: str) -> bool:
    digits = _digits(value)
    return bool(digits) and set(digits) == {"0"}


def _inn_spans(text: str, out: list[Span]) -> None:
    for match in _INN_CTX_RE.finditer(text):
        if _is_zero_number(match.group(1)):
            continue
        _add(text, out, match.start(1), match.end(1), "ИНН", 86)
    for match in _INN_REQUISITES_RE.finditer(text):
        if _is_zero_number(match.group(1)):
            continue
        _add(text, out, match.start(1), match.end(1), "ИНН", 86)
    for match in _INN12_RE.finditer(text):
        if _is_zero_number(match.group()):
            continue
        if not suppress_structural_span(text, "ИНН", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "ИНН", 55)


def _card_spans(text: str, out: list[Span]) -> None:
    for match in _CARD_SEP_RE.finditer(text):
        if not suppress_structural_span(text, "КАРТА", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "КАРТА", 78)
    for match in _CARD_CONT_RE.finditer(text):
        if not suppress_structural_span(text, "КАРТА", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "КАРТА", 78)
    for match in _CARD_MASKED_RE.finditer(text):
        if not suppress_structural_span(text, "КАРТА", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "КАРТА", 78)


def _account_spans(text: str, out: list[Span]) -> None:
    for match in _ACCOUNT_RE.finditer(text):
        if not suppress_structural_span(text, "СЧЕТ", match.start(), match.end()):
            _add(text, out, match.start(), match.end(), "СЧЕТ", 80)


def _passport_spans(text: str, out: list[Span]) -> None:
    for cue in _PASSPORT_CUE_RE.finditer(text):
        if _passport_blank_form(text, cue.start()):
            continue
        window_end = min(len(text), cue.end() + 70)
        window = text[cue.end():window_end]
        groups = []
        for match in _NUM_GROUP_RE.finditer(window):
            start = cue.end() + match.start()
            end = cue.end() + match.end()
            if _blank_form_between(text, cue.end(), start):
                continue
            if _passport_trap_before(text, start):
                continue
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
        latin_end = min(len(text), cue.end() + _PASSPORT_LATIN_CUE_WINDOW)
        for match in _LATIN_SERIES_RE.finditer(text, cue.end(), latin_end):
            if _blank_form_between(text, cue.end(), match.start()):
                continue
            _add(text, out, match.start(1), match.end(1), "ПАСПОРТ", 87)
    for cue in _SERIES_CUE_RE.finditer(text):
        if _passport_blank_form(text, cue.start()):
            continue
        window_end = min(len(text), cue.end() + 20)
        match = _NUM_GROUP_RE.search(text, cue.end(), window_end)
        if (
            match
            and len(_digits(match.group(1))) == 4
            and not _is_date_component(text, match.start(1), match.end(1))
        ):
            _add(text, out, match.start(1), match.end(1), "ПАСПОРТ", 88)
    for cue in _SERIES_CUE_RE.finditer(text):
        if _passport_blank_form(text, cue.start()):
            continue
        if not _series_has_value(text, cue):
            continue
        for match in _NUMBER_CUE_RE.finditer(
            text, max(0, cue.start() - 80), min(len(text), cue.end() + 80)
        ):
            if _passport_blank_form(text, match.start()):
                continue
            _add(text, out, match.start(1), match.end(1), "ПАСПОРТ", 86)
    for match in _TRACK_RE.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        if line_end < 0:
            line_end = len(text)
        if _PASSPORT_WORD_RE.search(text, line_start, line_end):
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


def _address_spans(text: str, out: list[Span]) -> None:
    """Узкие адресные форматы, которые модель систематически пропускает."""
    for match in _STREET_PHRASE_RE.finditer(text):
        prefix = text[max(0, match.start() - 40):match.start()]
        if _NON_ADDRESS_STREET_PREFIX_RE.search(prefix):
            continue
        _add(text, out, match.start(), match.end(), "АДРЕС", 46)
    for match in _APARTMENT_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "АДРЕС", 46)
    for match in _SECTION_RE.finditer(text):
        _add(text, out, match.start(), match.end(), "АДРЕС", 46)
    for match in _CITY_AFTER_CUE_RE.finditer(text):
        _add(text, out, match.start(1), match.end(1), "АДРЕС", 45)
    for match in _ADDRESS_CITY_RE.finditer(text):
        value = match.group(1)
        if value.lower() not in {"россия", "рф"}:
            _add(text, out, match.start(1), match.end(1), "АДРЕС", 45)
    for match in _ADDRESS_CITY_G_RE.finditer(text):
        value = match.group(1)
        if value.lower() not in {"россия", "рф", "город", "городе", "города"}:
            _add(text, out, match.start(1), match.end(1), "АДРЕС", 45)
    for line in _PIPE_LINE_RE.finditer(text):
        line_start = line.start()
        raw = line.group(0)
        cells: list[tuple[int, int, str, bool]] = []
        for cell in re.finditer(r"[^|]+", raw):
            value = cell.group().strip()
            if not value:
                continue
            leading = len(cell.group()) - len(cell.group().lstrip())
            start = line_start + cell.start() + leading
            end = line_start + cell.start() + len(cell.group().rstrip())
            hint = bool(_ROW_HINT_RE.search(value))
            cells.append((start, end, value, hint))
        if not cells:
            continue
        hints = sum(1 for _, _, _, hint in cells if hint)
        region = any(_ROW_REGION_RE.search(value) for _, _, value, _ in cells)
        if hints >= 2 or (hints >= 1 and region):
            for start, end, _, _ in cells:
                _add(text, out, start, end, "АДРЕС", 45)
        else:
            for start, end, _, hint in cells:
                if hint:
                    _add(text, out, start, end, "АДРЕС", 45)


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
    _address_spans(text, out)
    return out
