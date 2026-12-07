"""S02: гибридный маскировщик ПДн.

Механизмы:
- реквизиты (EMAIL/ТЕЛЕФОН/СНИЛС/ИНН/КАРТА/СЧЕТ/ПАСПОРТ) — регулярные выражения,
  форматные проверки и контрольные суммы там, где они различают похожие числа;
- ФИО — NER natasha (PER) + словарные граммемы pymorphy2 (Name/Surn/Patr) с
  контекстными исключениями (эпонимы, топонимы) + шаблоны инициалов;
- ДАТА_РОЖДЕНИЯ — числовые/словесные даты с контекстными и табличными признаками
  («дата рождения», «родился», «г.р.», «др», колонка «Дата», паспортные списки);
- АДРЕС — разбор адресных компонентов регулярными выражениями (включая ОКР/ФИАС,
  обратный порядок и OCR-постфиксы) + кластеры AddressExtractor natasha.

Контракт runner: stdin {"input": "<JSON-строка задачи>", "assets_dir": ...}
→ stdout {"answer": "<JSON-строка ответа>"}.
"""
from __future__ import annotations

import json
import re
import sys

TOKEN_RE = re.compile(r"[^\W_]+")

# ----------------------------------------------------------------------------- natasha

try:  # модели могут отсутствовать в облегчённом окружении — тогда работает regex-часть
    from natasha import AddrExtractor, Doc, MorphVocab, NewsEmbedding, NewsNERTagger, Segmenter
    _NATASHA_IMPORTED = True
except Exception:  # pragma: no cover - defensive
    _NATASHA_IMPORTED = False

_MODELS: dict[str, object] = {}


def _load_models():
    if not _NATASHA_IMPORTED:
        return None
    if "ok" in _MODELS:
        return _MODELS if _MODELS["ok"] else None
    try:
        segmenter = Segmenter()
        morph = MorphVocab()
        embedding = NewsEmbedding()
        ner = NewsNERTagger(embedding)
        addr = AddrExtractor(morph)
    except Exception:
        _MODELS["ok"] = False
        return None
    _MODELS.update(ok=True, segmenter=segmenter, morph=morph, ner=ner, addr=addr)
    return _MODELS


_GRAM_CACHE: dict[str, set[str]] = {}
_POS_CACHE: dict[str, str] = {}
_INAN_CACHE: dict[str, bool] = {}


def _analyze_word(word: str) -> tuple[set[str], str, bool]:
    """Возвращает (граммемы имени, POS первого разбора, inanimate у первого разбора)."""
    models = _load_models()
    key = word.lower()
    if key in _GRAM_CACHE:
        return _GRAM_CACHE[key], _POS_CACHE.get(key, ""), _INAN_CACHE.get(key, False)
    grams: set[str] = set()
    first_pos = ""
    inanimate = False
    if models:
        try:
            analyses = models["morph"](word)
            for index, parse in enumerate(analyses[:3]):
                tag = str(getattr(parse, "tag", ""))
                if index == 0:
                    first_pos = str(getattr(parse, "pos", ""))
                    inanimate = "inan" in tag
                for gram in ("Name", "Surn", "Patr", "Geox"):
                    if re.search(rf"(?:^|[, ]){gram}(?:[, ]|$)", tag):
                        grams.add(gram)
        except Exception:
            pass
    _GRAM_CACHE[key] = grams
    _POS_CACHE[key] = first_pos
    _INAN_CACHE[key] = inanimate
    return grams, first_pos, inanimate


def _grammemes(word: str) -> set[str]:
    return _analyze_word(word)[0]


def _natasha_doc(text: str):
    models = _load_models()
    if not models:
        return None, []
    try:
        doc = Doc(text)
        doc.segment(models["segmenter"])
        doc.tag_ner(models["ner"])
        parts = []
        for match in models["addr"](text):
            fact = match.fact.as_json if hasattr(match.fact, "as_json") else dict(match.fact)
            parts.append((match.start, match.stop, fact.get("type")))
        return doc, parts
    except Exception:
        return None, []


# ----------------------------------------------------------------------------- общие помощники


def _tokens(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def _inside(pos: int, end: int, spans) -> bool:
    return any(a <= pos and end <= b for a, b in spans)


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


# ----------------------------------------------------------------------------- EMAIL

EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])"
    r"[A-Za-z0-9._%+\-]{1,64}"
    r"(?:@|\s*\(at\)\s*|\s*\[at\]\s*|\s+at\s+|\s+собака\s+|\s+собачка\s+|\s+dog\s+)"
    r"[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,63}"
    r"(?![A-Za-z0-9\-])",
    re.IGNORECASE,
)


def email_spans(text: str):
    return [(m.start(), m.end()) for m in EMAIL_RE.finditer(text)]


# ----------------------------------------------------------------------------- ТЕЛЕФОН

PHONE_NUM_RE = re.compile(
    r"(?<![\d])"
    r"(?:\+7|8|7)[\s\-‑–—(]*\d{3}[\s\-‑–—)]*\d{3}[\s\-‑–—]*\d{2}[\s\-‑–—]*\d{2}"
    r"(?![\d])"
)
# 10 цифр в скобочном/разделённом виде без кода страны: (999) 123-45-67 / 999 123 45 67
PHONE_LOCAL_RE = re.compile(
    r"(?<![\d])"
    r"(?:\(\d{3}\)[\s\-‑–—]*\d{3}[\s\-‑–—]*\d{2}[\s\-‑–—]*\d{2}"
    r"|\d{3}[\s\-‑–—]+\d{3}[\s\-‑–—]+\d{2}[\s\-‑–—]+\d{2})"
    r"(?![\d])"
)

_NUM_WORDS = {
    "ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
    "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900, "тысяча": 1000,
}
_WORD_RE = re.compile(r"[А-Яа-яЁё\-]+")


def _number_word_groups(word_list: list[str]) -> list[int] | None:
    """Собирает произнесённые числа в группы: «девятьсот один» → 901, «пятьдесят шесть» → 56.

    Граница группы — после единиц/подростков или при втором десятке подряд
    («сто пятьдесят тридцать» → 150, 30).
    """
    groups: list[int] = []
    current = 0
    has_tens = False
    for word in word_list:
        value = _NUM_WORDS.get(word.lower())
        if value is None or value == 1000:
            return None
        if value >= 100:
            if current:
                groups.append(current)
            current = value
            has_tens = False
        elif value >= 20:
            if has_tens:
                groups.append(current)
                current = 0
            current += value
            has_tens = True
        elif value >= 10:
            if has_tens:
                groups.append(current)
                current = 0
            current += value
            groups.append(current)
            current = 0
            has_tens = False
        else:
            current += value
            groups.append(current)
            current = 0
            has_tens = False
    if current:
        groups.append(current)
    return groups


def _word_phone_spans(text: str):
    spans = []
    for match in re.finditer(r"(?i)(?<![А-Яа-яЁё])(?:плюс\s+семь|восемь|семь)\s+", text):
        position = match.end()
        words: list[str] = []
        end = position
        for word_match in _WORD_RE.finditer(text, position):
            if text[end:word_match.start()].strip(" \t,."):
                break
            word = word_match.group(0).lower()
            if word not in _NUM_WORDS:
                break
            words.append(word)
            end = word_match.end()
            if len(words) >= 14:
                break
        groups = _number_word_groups(words)
        if not groups or len(groups) < 4:
            continue
        digits = "".join(str(value) for value in groups)
        if 7 <= len(digits) <= 11:
            spans.append((match.start(), end))
    return spans


def phone_spans(text: str):
    spans = [(m.start(), m.end()) for m in PHONE_NUM_RE.finditer(text)]
    spans += [(m.start(), m.end()) for m in PHONE_LOCAL_RE.finditer(text)]
    spans += _word_phone_spans(text)
    return spans


# ----------------------------------------------------------------------------- числовые реквизиты

SNILS_FORMATTED_RE = re.compile(
    r"(?<!\d)\d{3}[\s\-‑]\d{3}[\s\-‑]\d{3}[\s\-‑]?\d{2}(?!\d)"
)
SNILS_PLAIN_RE = re.compile(r"(?<!\d)\d{11}(?!\d)")
INN_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")
INN_GROUPED_RE = re.compile(r"(?<!\d)\d{4}\s\d{4}\s\d{4}(?![\s\-]?\d)")
CARD_RE = re.compile(
    r"(?<!\d)(?:\d{16}|\d{4}[\s\-‑]\d{4}[\s\-‑]\d{4}[\s\-‑]\d{4})(?!\d)"
)
ACCOUNT_RE = re.compile(
    r"(?<!\d)40817[\s\-‑]?\d{3}[\s\-‑]?\d[\s\-‑]?\d{4}[\s\-‑]?\d{7}(?!\d)"
)

_DIGITS_RE = re.compile(r"\D")

_ID_NEGATIVE = re.compile(
    r"(?:обращени|реестров|серийн|ключа|шпи|трек|отправлени|бланк|заявк|нотариус|"
    r"договор[а-яё]*\s+№|сч[её]т\s+на\s+оплату|огрнип)",
    re.IGNORECASE,
)
_SNILS_POSITIVE = re.compile(r"(?:снилс|страхов\w*\s+(?:номер|свидетельств))", re.IGNORECASE)


def _context(text: str, start: int, end: int, width: int = 45) -> str:
    return text[max(0, start - width):end + width]


def snils_spans(text: str):
    spans = []
    for regex in (SNILS_FORMATTED_RE, SNILS_PLAIN_RE):
        for match in regex.finditer(text):
            digits = _DIGITS_RE.sub("", match.group(0))
            if len(digits) != 11:
                continue
            prefix = text[max(0, match.start() - 60):match.start()]
            negative = list(_ID_NEGATIVE.finditer(prefix))
            positive = list(_SNILS_POSITIVE.finditer(prefix))
            if negative:
                last_negative = max(item.end() for item in negative)
                last_positive = max(item.end() for item in positive) if positive else -1
                if last_negative > last_positive:
                    continue
            spans.append((match.start(), match.end()))
    return spans


def inn_spans(text: str):
    spans = [(m.start(), m.end()) for m in INN_RE.finditer(text)]
    for match in INN_GROUPED_RE.finditer(text):
        if re.search(r"\d\s$", text[max(0, match.start() - 2):match.start()]):
            continue
        spans.append((match.start(), match.end()))
    return spans


def card_spans(text: str):
    spans = []
    for match in CARD_RE.finditer(text):
        digits = _DIGITS_RE.sub("", match.group(0))
        if len(digits) != 16:
            continue
        context = _context(text, match.start(), match.end(), 30)
        if _luhn(digits) or re.search(r"карт", context, re.IGNORECASE):
            spans.append((match.start(), match.end()))
    return spans


def account_spans(text: str):
    return [(m.start(), m.end()) for m in ACCOUNT_RE.finditer(text)]


PASSPORT_POSITIVE = re.compile(r"паспорт", re.IGNORECASE)
PASSPORT_NEGATIVE = re.compile(
    r"(?:бланк|строгой\s+отчётности|строгой\s+отчетности|свидетельств|обращени|заявк|"
    r"сч[её]т\s+на\s+оплату)",
    re.IGNORECASE,
)
SERIES_MARKER = re.compile(r"(?:сери[яию])", re.IGNORECASE)


def _date_adjacent(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 5):start]
    after = text[end:end + 5]
    return bool(re.search(r"\d{1,2}[./-]$", before) or re.match(r"[./-]\d", after))


def _passport_negative(text: str, start: int, end: int) -> bool:
    return bool(PASSPORT_NEGATIVE.search(text[max(0, start - 35):end + 18]))


def passport_spans(text: str):
    spans = []
    # Пара «серия + номер»: 4 цифры (в т.ч. 2+2) и 6 цифр через №/пробелы.
    pair_re = re.compile(
        r"(?<!\d)(\d{2}\s?\d{2}|\d{4})[\s№.]*(\d{6})(?!\d)"
    )
    series_pair = re.compile(
        r"(?:сери[яию]|серия\s+и\s+номер|паспорт[а-яё]*)[^\n]{0,40}$", re.IGNORECASE
    )
    for match in pair_re.finditer(text):
        series_start, series_end = match.start(1), match.end(1)
        if _date_adjacent(text, series_start, series_end):
            continue
        before = text[max(0, series_start - 55):series_start]
        after = text[match.end(2):match.end(2) + 25]
        if _passport_negative(text, series_start, match.end(2)):
            continue
        if series_pair.search(before) or PASSPORT_POSITIVE.search(before[-40:]) or re.match(
            r"\s*,?\s*выдан", after, re.IGNORECASE
        ):
            spans.append((series_start, match.end(2)))
    for match in re.finditer(r"(?<!\d)\d{4}(?!\d)", text):
        if _date_adjacent(text, match.start(), match.end()):
            continue
        context = _context(text, match.start(), match.end(), 80)
        negative = _passport_negative(text, match.start(), match.end())
        if not PASSPORT_POSITIVE.search(context) or negative:
            continue
        near = text[max(0, match.start() - 45):match.end() + 45]
        no_after = text[match.end():match.end() + 15]
        if SERIES_MARKER.search(near) or re.match(r"\s*№", no_after):
            spans.append((match.start(), match.end()))
    for match in re.finditer(r"(?<!\d)\d{2}\s\d{2}(?!\d)", text):
        if _date_adjacent(text, match.start(), match.end()):
            continue
        context = _context(text, match.start(), match.end(), 60)
        negative = _passport_negative(text, match.start(), match.end())
        if not PASSPORT_POSITIVE.search(context) or negative:
            continue
        near = text[max(0, match.start() - 45):match.end() + 45]
        if SERIES_MARKER.search(near):
            spans.append((match.start(), match.end()))
    for match in re.finditer(r"(?<!\d)\d{6}(?!\d)", text):
        context = _context(text, match.start(), match.end(), 60)
        negative = _passport_negative(text, match.start(), match.end())
        if not PASSPORT_POSITIVE.search(context) or negative:
            continue
        spans.append((match.start(), match.end()))
    return spans


# ----------------------------------------------------------------------------- ФИО

EPONYM_PREFIX = re.compile(
    r"(?:им\.|имени|в\s+честь|памятник\w*|школ\w*|центр\w*|кафедр\w*|"
    r"университет\w*|институт\w*|больниц\w*|поликлиник\w*|театр\w*|музе\w*|"
    r"завод\w*|ул\.|улица|проспект|пр-т|пр-кт|переулок|пер\.|шоссе|"
    r"набереж\w*|площад\w*|проезд|бульвар|б-р|аллея|линия|тупик|тракт|микрорайон|"
    r"город|г\.|пос\.|село|деревня|район|област\w*|край|республик\w*|"
    r"(?:им\.|имени|памятник\w*|школ\w*|центр\w*|кафедр\w*|университет\w*|"
    r"институт\w*|больниц\w*|поликлиник\w*|театр\w*|музе\w*|завод\w*)"
    r"\s+(?:[А-ЯЁ]\.\s?)+)\s*$",
    re.IGNORECASE,
)
DISEASE_PREFIX = re.compile(
    r"(?:синдром\w*|болезн\w*|тетрад\w*|диагноз\w*|признак\w*)\s*$", re.IGNORECASE
)
PERSON_PREFIX = re.compile(
    r"(?:уважаем\w*|гражданин\w*|гражданк\w*|подпись|заявитель|доверитель|"
    r"сотрудник\w*|меня\s+зовут|зовут|клиент\s*:|оператор\s*:|в\s+присутствии)\s*$",
    re.IGNORECASE,
)
FIO_LABELS = {
    "отчество", "имя", "фамилия", "дата", "подпись", "фио", "ректор", "слушали",
    "слушала", "арендатор", "наниматель", "нанимателем", "сертификат", "основание",
    "осмотрен", "осмотрена", "невролог", "неврологом", "врач", "клиент", "оператор",
    "директор", "заявитель", "представитель", "секретарь", "главный", "ведущий",
}
PATRONYMIC_RE = re.compile(r"(?:ович|евич|ич|овна|евна|ична|инична)$")
MONTH_NAMES = {
    "января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
    "сентября", "октября", "ноября", "декабря",
}
AMBIGUOUS_NAMES = {"надежда", "вера", "любовь", "слава", "роман", "мороз", "роза", "лилия"}


def _trim_ner_span(text: str, start: int, end: int) -> list[tuple[int, int]]:
    tokens = [
        m for m in TOKEN_RE.finditer(text) if m.start() >= start and m.end() <= end
    ]
    if not tokens:
        return []
    flags = []
    for token in tokens:
        word = token.group(0)
        grams, pos, inanimate = _analyze_word(word)
        is_initial = len(word) == 1 and word.isupper()
        geox_only = "Geox" in grams and not (grams & {"Name", "Surn", "Patr"})
        proper_like = word[:1].isupper() and pos in {"NOUN", "ADJ"} and not geox_only
        flag = bool(grams & {"Name", "Surn", "Patr"}) or is_initial or proper_like
        if word.lower() in FIO_LABELS:
            flag = False
        flags.append(flag)
    runs: list[list] = []
    current: list = []
    for token, flagged in zip(tokens, flags, strict=True):
        if flagged:
            current.append(token)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    result = []
    for run in runs:
        run_start, run_end = run[0].start(), run[-1].end()
        prefix = text[max(0, run_start - 30):run_start]
        if EPONYM_PREFIX.search(prefix) or DISEASE_PREFIX.search(prefix):
            continue
        sentence_prefix = text[max(0, run_start - 4):run_start]
        at_sentence_start = bool(re.search(r"(?:^|[.!?\n]\s*)$", sentence_prefix))
        next_match = TOKEN_RE.search(text, run_end)
        person_context = bool(PERSON_PREFIX.search(text[max(0, run_start - 40):run_start]))
        if (
            at_sentence_start
            and not person_context
            and next_match is not None
            and next_match.group(0)[:1].islower()
        ):
            continue
        result.append((run_start, run_end))
    return result

INITIALS_RE = re.compile(
    r"(?<![А-ЯЁа-яё])[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\s+[А-ЯЁ]\.\s?[А-ЯЁ]\."
    r"|(?<![А-ЯЁа-яё])[А-ЯЁ]\.\s?[А-ЯЁ]\.\s?[А-ЯЁ][а-яё]+"
    r"|(?<![А-ЯЁа-яё])[А-ЯЁ][а-яё]+\s+[А-ЯЁ]\s+[А-ЯЁ](?![а-яё])"
)

CHAT_STYLE = re.compile(
    r"\d{1,2}:\d{2}\s*[—–-]\s*[A-Za-zА-Яа-яЁё]+:|написал[а-яё]*|чат|"
    r"клиент\s*:|оператор\s*:|меня\s+зовут|запись\s+разговора|пункт\s+выдачи|"
    r"передай|перезвонил|напомни",
    re.IGNORECASE,
)
INFORMAL_START = re.compile(r"^[а-яё]", re.IGNORECASE)
AUTHOR_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:\d{1,2}:\d{2}\s*[—–-]\s*)?"
    r"([А-ЯЁа-яё][а-яё\-]*(?:\s+[А-ЯЁа-яё][а-яё\-]+)?)\s*:"
)
WROTE_RE = re.compile(
    r"(?:^|\n)([А-ЯЁа-яё][а-яё\-]*(?:\s+[А-ЯЁа-яё][а-яё\-]+){0,2})\s+wrote:"
)
FIO_STOP = {
    "я", "ты", "он", "она", "оно", "мы", "вы", "они", "это", "все", "всё", "тот",
    "фио", "инн", "огрнип", "снилс", "паспорт", "телефон", "адрес", "подпись",
    "дата", "итого", "сумма", "заявитель", "директор", "оператор", "клиент",
    "врач", "мвд", "уфмс", "ооо", "пао", "ао", "ип", "рф", "гу", "отдел", "отделением",
}
ABBREVIATIONS = {
    "огрнип", "кпп", "бик", "окпо", "октмо", "снилс", "инн", "паспорт", "мвд",
    "уфмс", "фмс", "жкх", "гибдд", "росреестр", "гис", "эп", "мск", "шпи",
}


def fio_spans(text: str, doc, parts) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if doc is not None:
        try:
            for span in doc.spans:
                if span.type != "PER":
                    continue
                spans.extend(_trim_ner_span(text, span.start, span.stop))
        except Exception:
            pass
    chat = bool(CHAT_STYLE.search(text))
    for author in AUTHOR_RE.finditer(text):
        value = author.group(1).strip()
        first_word = value.split()[0].lower() if value.split() else ""
        if first_word in FIO_LABELS or first_word in FIO_STOP:
            continue
        if chat:
            spans.append((author.start(1), author.end(1)))
    for wrote in WROTE_RE.finditer(text):
        value = wrote.group(1).strip()
        first_word = value.split()[0].lower() if value.split() else ""
        if first_word in FIO_LABELS or first_word in FIO_STOP:
            continue
        spans.append((wrote.start(1), wrote.end(1)))
    for match in TOKEN_RE.finditer(text):
        word = match.group(0)
        lowered = word.lower()
        if len(word) < 2 or lowered in FIO_STOP:
            continue
        grams, first_pos, inanimate = _analyze_word(word)
        if not grams:
            if chat and len(lowered) >= 5 and PATRONYMIC_RE.search(lowered):
                spans.append((match.start(), match.end()))
            continue
        prefix = text[max(0, match.start() - 25):match.start()]
        if DISEASE_PREFIX.search(prefix):
            continue
        window = text[max(0, match.start() - 35):match.end() + 35]
        neighbor_name = any(
            other.start() != match.start()
            and bool(_analyze_word(other.group(0))[0] & {"Surn", "Patr", "Name"})
            for other in TOKEN_RE.finditer(window)
        )
        person_context = bool(PERSON_PREFIX.search(text[max(0, match.start() - 40):match.start()]))
        if lowered in MONTH_NAMES and not neighbor_name:
            continue
        if (
            lowered in AMBIGUOUS_NAMES
            and inanimate
            and not neighbor_name
            and not person_context
        ):
            continue
        sentence_prefix = text[max(0, match.start() - 4):match.start()]
        at_sentence_start = bool(re.search(r"(?:^|[.!?\n]\s*)$", sentence_prefix))
        next_match = TOKEN_RE.search(text, match.end())
        after_word = text[match.end():match.end() + 2]
        if (
            word[:1].isupper()
            and at_sentence_start
            and not neighbor_name
            and not person_context
            and not after_word.startswith(":")
            and next_match is not None
            and next_match.group(0)[:1].islower()
        ):
            continue
        if "Geox" in grams and not (grams & {"Name", "Surn", "Patr"}):
            continue
        if word.isupper() and (len(word) <= 4 or lowered in ABBREVIATIONS):
            continue
        if "Name" in grams and not (grams & {"Surn", "Patr"}) and first_pos not in {"NOUN", ""}:
            continue
        if EPONYM_PREFIX.search(prefix):
            continue
        if word[:1].isupper():
            spans.append((match.start(), match.end()))
        elif person_context and (grams & {"Name", "Surn", "Patr"}):
            spans.append((match.start(), match.end()))
        elif chat:
            if "Name" in grams and "Surn" not in grams:
                spans.append((match.start(), match.end()))
            elif len(lowered) >= 5 and PATRONYMIC_RE.search(lowered):
                spans.append((match.start(), match.end()))
            elif "Surn" in grams:
                window = text[max(0, match.start() - 30):match.end() + 30]
                introduces = re.search(
                    r"(?:меня\s+зовут|зовут|клиент\s*:|оператор\s*:|спасибо|"
                    r"в\s+присутствии)\s*$",
                    text[max(0, match.start() - 40):match.start()],
                    re.IGNORECASE,
                )
                adjacent_name = any(
                    "Name" in _analyze_word(other.group(0))[0]
                    for other in TOKEN_RE.finditer(window)
                )
                if introduces or adjacent_name:
                    spans.append((match.start(), match.end()))
    for match in INITIALS_RE.finditer(text):
        prefix = text[max(0, match.start() - 25):match.start()]
        if EPONYM_PREFIX.search(prefix):
            continue
        spans.append((match.start(), match.end()))
    return spans


# ----------------------------------------------------------------------------- ДАТА_РОЖДЕНИЯ

_MONTH = (
    r"(?:январ[яе]|феврал[яе]|март[ае]|апрел[яе]|ма[яе]|июн[яе]|июл[яе]|"
    r"август[ае]|сентябр[яе]|октябр[яе]|ноябр[яе]|декабр[яе])"
)
_DAY_WORD = (
    r"(?:(?:двадцать|тридцать)\s+)?(?:перв|втор|трет|четв[её]рт|пят|шест|седьм|"
    r"восьм|девят|десят|одиннадцат|двенадцат|тринадцат|четырнадцат|пятнадцат|"
    r"шестнадцат|семнадцат|восемнадцат|девятнадцат|двадцат|тридцат)[а-яё]*"
)
_YEAR_WORD = r"(?:(?:тысяча|две\s+тысячи|двухтысячн)[а-яё]*(?:\s+[а-яё]+){0,4})"

WORD_DATE_RE = re.compile(
    _DAY_WORD + r"\s+" + _MONTH + r"\s+" + _YEAR_WORD + r"\s+года", re.IGNORECASE
)
WORDNUM_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s+" + _MONTH + r"\s+(\d{4})(?:\s+(?:года|г\.))?",
    re.IGNORECASE,
)
NUM_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](\d{2,4})(?!\d)")
ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})[./-](\d{2})[./-](\d{2})(?!\d)")

DATE_MARK = re.compile(
    r"(?:дата\s+рождения(?:\s+реб[её]нка)?|рождения|родил(?:ся|ась|а)|рожден[а-яё]*|"
    r"(?<![\wа-яё])г\.\s*р\.|(?:^|[^\wа-яё])др(?:$|[^\wа-яё])|"
    r"дню\s+рождения|день\s+рождения)",
    re.IGNORECASE,
)
DATE_MARK_AFTER = re.compile(r"^\s*\)?\s*\(?\s*г\.\s*р\.", re.IGNORECASE)
DATE_NEG_BEFORE = re.compile(
    r"(?:\bот|\bпо|\bдо|\bвыдан[а-яё]*|\bвыдач[а-яё]*|\bподписан[а-яё]*|"
    r"\bсоставлен[а-яё]*|\bознакомлен[а-яё]*|\bприказ[а-яё]*|\bдоговор[а-яё]*|"
    r"\bпротокол[а-яё]*|\bдата(?!\s+рождения)|\bоплат[а-яё]*|\bОГРНИП|"
    r"\bсч[её]т\s+на\s+оплату|\bв\s+архиве\s+с|\bна\s+уч[её]те\s+с)\s*$",
    re.IGNORECASE,
)
DATE_NEG_AFTER = re.compile(r"^\s*,?\s*код\s+подразделения", re.IGNORECASE)
DATE_ID_AFTER = re.compile(r"^\s*[,;]?\s*(?:паспорт|снилс|инн)", re.IGNORECASE)
DATE_NAMEISH = re.compile(
    r"[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){1,3}|[А-ЯЁ][а-яё]+\s+[А-ЯЁ]\.\s?[А-ЯЁ]\."
)


def _date_candidates(text: str):
    candidates = []
    for regex, kind in (
        (NUM_DATE_RE, "num"), (ISO_DATE_RE, "iso"),
        (WORDNUM_DATE_RE, "wordnum"), (WORD_DATE_RE, "word"),
    ):
        for match in regex.finditer(text):
            candidates.append((match.start(), match.end(), kind))
    candidates.sort()
    deduped = []
    for start, end, kind in candidates:
        if deduped and start < deduped[-1][1]:
            continue
        deduped.append((start, end, kind))
    return deduped


def _table_birth_ranges(text: str):
    ranges: list[tuple[int, int]] = []
    lines = text.split("\n")
    offsets = []
    position = 0
    for line in lines:
        offsets.append(position)
        position += len(line) + 1
    header = None
    header_offset = None
    for index, line in enumerate(lines):
        cells = [cell.strip().lower() for cell in line.strip().strip("|").split("|")]
        if any("фио" in cell for cell in cells) and any(
            re.fullmatch(r"дата(\s+рождения)?", cell) for cell in cells
        ):
            header = cells
            header_offset = offsets[index]
            break
    if header is None:
        return ranges
    indices = [i for i, cell in enumerate(header) if re.fullmatch(r"дата(\s+рождения)?", cell)]
    for index, line in enumerate(lines):
        if offsets[index] <= header_offset or not line.strip().startswith("|"):
            continue
        if offsets[index] - header_offset > 1600:
            break
        cells = line.strip().strip("|").split("|")
        cursor = 0
        for column, cell in enumerate(cells):
            found = line.find(cell, cursor)
            cursor = found + len(cell)
            if column in indices and found >= 0:
                ranges.append((offsets[index] + found, offsets[index] + found + len(cell)))
    return ranges


def _semicolon_row(text: str, start: int, end: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line = text[line_start:line_end if line_end != -1 else len(text)]
    position = 0
    parts = []
    for segment in line.split(";"):
        parts.append((line_start + position, line_start + position + len(segment), segment.strip()))
        position += len(segment) + 1
    for index, (seg_start, seg_end, _) in enumerate(parts):
        if not (seg_start <= start and end <= seg_end):
            continue
        if len(parts) < 3:
            return False
        has_id = any(
            re.search(r"\d{3}[- ]\d{3}[- ]\d{3}[- ]?\d{2}|\d{11}|\d{12}", value)
            for _, _, value in parts
        )
        name_before = bool(DATE_NAMEISH.search(text[max(0, start - 110):start])) or any(
            DATE_NAMEISH.search(value) for _, _, value in parts[:index]
        )
        return has_id and name_before
    return False


def _name_before_id_after(text: str, start: int, end: int) -> bool:
    prefix = text[max(0, start - 70):start]
    if not DATE_NAMEISH.search(prefix):
        return False
    return bool(re.match(r"^\s{2,}\s*(?:снилс|инн|паспорт)", text[end:end + 20], re.IGNORECASE))


def _classify_date(text: str, start: int, end: int, kind: str, candidates, table_ranges) -> bool:
    window_start = max(0, start - 90)
    prefix = text[window_start:start]
    postfix = text[end:end + 25]
    marker = False
    for match in DATE_MARK.finditer(prefix):
        marker_end = window_start + match.end()
        if any(marker_end < cand_start < start for cand_start, _, _ in candidates):
            continue
        if start - marker_end > 60:
            continue
        marker = True
    marker_after = bool(DATE_MARK_AFTER.match(postfix))
    table = any(a <= start and end <= b for a, b in table_ranges)
    id_after = bool(DATE_ID_AFTER.match(postfix))
    semicolon = _semicolon_row(text, start, end)
    name_id = _name_before_id_after(text, start, end)
    structural = table or id_after or semicolon or name_id
    negative = bool(DATE_NEG_BEFORE.search(prefix[-30:])) or bool(DATE_NEG_AFTER.match(postfix))
    accepted = kind == "word" or marker or marker_after or structural
    if negative and not (marker or marker_after):
        accepted = False
    return accepted


def date_spans(text: str):
    candidates = _date_candidates(text)
    table_ranges = _table_birth_ranges(text)
    return [
        (start, end)
        for start, end, kind in candidates
        if _classify_date(text, start, end, kind, candidates, table_ranges)
    ]


# ----------------------------------------------------------------------------- АДРЕС

_C = r"(?-i:[А-ЯЁ])(?-i:[а-яё\-]+)"
_C2 = rf"{_C}(?:[ \t]+{_C}){{0,2}}"
_CLOW = r"(?-i:[а-яё])(?-i:[а-яё\-]+)"
_NUM = r"(?<!\d)\d{1,3}[А-Яа-яA-Za-z]?(?:[/\-]\d{1,4}[А-Яа-яA-Za-z]?)?(?![\d])(?![.,/\-]\d)"
_NUM6 = r"(?<!\d)\d{6}(?!\d)"
_REGION = (
    rf"(?:{_C2}\s+(?:област[ьи]|обл\.?|край|республика|респ\.?)|"
    rf"(?:республика|респ\.?|АО)\s+{_C2}|{_C2}\s+автономный\s+округ(?:\s*-\s*{_C2})?)"
)
_CITY = (
    rf"(?:городской\s+округ\s+город\s+{_C2}|г\.?\s*{_C2}|город\s+{_C2}|{_C2}\s+ГОРОД)"
)
_TYPES = (
    r"(?:улица|улице|улицы|ул|проспект|проспекте|пр-т|пр-кт|просп|переулок|переулке|"
    r"пер|набережная|набережной|наб|площадь|площади|пл|проезд|проезде|пр-д|шоссе|ш|"
    r"бульвар|бульваре|б-р|линия|линии|аллея|аллее|тупик|тупике|туп|тракт|тракте|"
    r"микрорайон|микрорайоне|мкр|шелища)(?![а-яё])"
)
_STREET = (
    rf"(?:(?:{_TYPES})\.?[ \t]*{_C2}|(?:{_TYPES})\.?[ \t]*{_CLOW}|"
    rf"{_C2}\s+(?:УЛИЦА|ШОССЕ|ТРАКТ|ПРОСПЕКТ|ПЕРЕУЛОК|ПЛОЩАДЬ|БУЛЬВАР|ЛИНИЯ|АЛЛЕЯ|"
    rf"ТУПИК|ПРОЕЗД|НАБЕРЕЖНАЯ|МИКРОРАЙОН|ПРОУЛОК))"
)
_HOUSE = rf"(?:(?:дом|д\.?)\s*(?:№\s*)?{_NUM})"
_CORPUS = r"(?:корпус|корп\.?|строение|стр\.?)\s*№?\s*\d+[А-Яа-я]?"
_FLAT = r"(?:квартира|кв\.?)\s*№?\s*\d+[А-Яа-я]?"
_SEP = r"\s*,?\s*"

ADDRESS_PATTERNS = [
    re.compile(
        rf"(?:{_NUM6}{_SEP})?(?:{_REGION}{_SEP})?(?:{_CITY}{_SEP})?(?:{_STREET}){_SEP}"
        rf"(?:{_HOUSE})(?:{_SEP}(?:{_CORPUS}))*(?:{_SEP}(?:{_FLAT}))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:{_NUM6}{_SEP})?(?:{_REGION}{_SEP})?(?:{_CITY}{_SEP})?(?:{_STREET}){_SEP}(?:{_FLAT})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:{_HOUSE})\s+по\s+(?:улице|ул\.?|проспекту|переулку|шоссе|проезду|набережной|"
        rf"площади|бульвару|аллее|тупику|тракту|линии)[ \t]+{_C2}"
        rf"(?:{_SEP}(?:{_CORPUS}))*(?:{_SEP}(?:{_FLAT}))?"
        rf"(?:\s+в\s+г\.?\s*{_C2})?",
        re.IGNORECASE,
    ),
    re.compile(rf"(?:{_FLAT})\s+в\s+г\.?\s*{_C2}(?:{_SEP}(?:{_FLAT}))?", re.IGNORECASE),
    re.compile(
        rf"(?:{_C2}){_SEP}(?:{_NUM})(?:{_SEP}(?:{_CORPUS}))*(?:{_SEP}(?:{_FLAT}))?",
        re.IGNORECASE,
    ),
    re.compile(rf"(?:{_C2}){_SEP}(?:{_NUM})", re.IGNORECASE),
    re.compile(
        rf"(?:{_CLOW})\s+(?:{_NUM})(?:\s+(?:кв\.?|квартира)\s*\d+[А-Яа-я]?)?",
        re.IGNORECASE,
    ),
    re.compile(rf"(?:{_C2}){_SEP}(?:{_NUM})\s*[-–]\s*\d+", re.IGNORECASE),
    re.compile(
        rf"(?:{_STREET}){_SEP}(?:{_NUM})(?:{_SEP}(?:{_CORPUS}))*(?:{_SEP}(?:{_FLAT}))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:{_C2}){_SEP}(?:{_HOUSE})(?:{_SEP}(?:{_CORPUS}))*(?:{_SEP}(?:{_FLAT}))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:{_CLOW}){_SEP}(?:{_NUM})(?:{_SEP}(?:{_FLAT}))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:{_CLOW}){_SEP}(?:{_HOUSE})(?:{_SEP}(?:{_CORPUS}))*(?:{_SEP}(?:{_FLAT}))?",
        re.IGNORECASE,
    ),
]

ADDRESS_CONTEXT = re.compile(
    r"(?:жив[уё]т?\s+(?:на|в)|живёт\s+(?:на|в)|прожива(?:ет|ю)\s+(?:один\s+|одна\s+)?(?:на|в)|"
    r"прописан[а-яё]*|адрес(?:\s+(?:регистрации|проживания|места\s+жительства))?\s*[:\-]?|"
    r"по\s+адресу|зарегистрирован[а-яё]*\s+по\s+адресу|квартиру\s+посуточно|"
    r"(?:^|[^\wа-яё])(?:я|он|она|мы|вы|они)\s+(?:на|в))[\s,.:;\-—]*$",
    re.IGNORECASE,
)
ADDRESS_CONTEXT_AFTER = re.compile(r"(?:живу|живёт|живет|проживаю|проживает)\b", re.IGNORECASE)
ADDRESS_STOP = {
    "дата", "подпись", "заявитель", "фио", "номер", "заявка", "ведомость", "осмотр",
    "приказ", "договор", "протокол", "итого", "сумма", "размер", "размере", "карту",
    "карта", "счет", "счёт", "оплата", "всего", "страница", "телефон", "адрес",
}

_ADDR_USEFUL = {
    "индекс", "область", "край", "республика", "автономный округ", "город",
    "посёлок", "село", "деревня", "улица", "переулок", "площадь", "проспект",
    "бульвар", "шоссе", "набережная", "проезд", "дом", "корпус", "строение",
    "квартира",
}
_ADDR_GAP_OK = re.compile(
    r"^(?:[\s,.;:№\-–—/()]*|(?:обл\.?|область|край|респ\.?|республика|городской|округ|"
    r"город|гор\.?|г\.?|пос[ёе]лок|пос\.?|село|с\.?|деревня|дер\.?|район|р-н|улица|"
    r"ул\.?|проспект|пр-т|просп\.?|переулок|пер\.?|набережная|набережной|наб\.?|"
    r"площадь|площади|пл\.?|проезд|проезде|пр-д|шоссе|ш\.?|бульвар|б-р|линия|линии|"
    r"аллея|аллее|тупик|тупике|туп\.?|тракт|микрорайон|микрорайоне|мкр\.?|дом|д\.?|"
    r"корпус|корп\.?|строение|стр\.?|квартира|кв\.?|офис|оф\.?|помещение|пом\.?|№|"
    r"в|по|на|и|автономный)\s*|\d+[А-Яа-яA-Za-z]?(?:[/\-]\d+[А-Яа-яA-Za-z]?)?\s*)*$",
    re.IGNORECASE,
)
_ADDR_HOUSE_TAIL = re.compile(
    r"^\s*,?\s*(?:дом\s*|д\.?\s*)?(?:№\s*)?\d{1,3}[А-Яа-яA-Za-z]?"
    r"(?:[/\-]\d{1,4}[А-Яа-яA-Za-z]?)?\s*"
    r"(?:,?\s*(?:корпус|корп\.?|строение|стр\.?)\s*№?\s*\d+[А-Яа-я]?)?\s*"
    r"(?:,?\s*(?:квартира|кв\.?)\s*№?\s*\d+[А-Яа-я]?)?",
    re.IGNORECASE,
)


def _row_support(text: str, start: int, end: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line = text[line_start:line_end if line_end != -1 else len(text)]
    has_id = bool(re.search(
        r"\d{3}[- ]\d{3}[- ]\d{3}|\d{11}|\d{12}|\d{1,2}[./]\d{1,2}[./]\d{2,4}",
        line,
    ))
    prefix = text[max(0, start - 100):start]
    name_before = bool(DATE_NAMEISH.search(prefix)) or bool(
        re.search(r"[А-ЯЁ][а-яё\-]+|[А-ЯЁ]{3,}", prefix)
    )
    return has_id and name_before


def _regex_address_spans(text: str):
    spans = []
    for pattern_index, pattern in enumerate(ADDRESS_PATTERNS):
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            segment = match.group(0)
            if pattern_index >= 4:
                first = re.match(r"(?-i:[А-ЯЁа-яё])[а-яё\-]+", segment)
                if first and first.group(0).lower() in ADDRESS_STOP:
                    continue
                context = bool(ADDRESS_CONTEXT.search(text[max(0, start - 45):start])) or bool(
                    ADDRESS_CONTEXT_AFTER.search(text[end:end + 60])
                )
                if pattern_index in (4, 10) and _row_support(text, start, end):
                    context = True
                has_flat = bool(re.search(r"(?:кв\.?|квартира)\s*\d", segment, re.IGNORECASE))
                has_type = bool(
                    re.search(
                        r"(?:улица|ул\.|дом|д\.|проспект|переул|проезд|шоссе|бульвар|"
                        r"набереж|площад|тупик|линия|аллея|тракт|микрорайон)",
                        segment,
                        re.IGNORECASE,
                    )
                )
                if not (context or has_flat and has_type):
                    if pattern_index == 5 or not has_flat:
                        continue
                if pattern_index == 6 and not context:
                    continue
                if pattern_index == 5 and not has_flat:
                    continue
                if pattern_index == 7 and not (context or has_flat):
                    continue
                if pattern_index == 8 and not (has_type or has_flat or context):
                    continue
                if pattern_index == 9 and not (has_flat or context):
                    continue
                if pattern_index == 10 and not (context or has_flat):
                    continue
                if pattern_index == 11 and not (context or has_flat):
                    continue
            spans.append((start, end))
    return spans


def _extractor_address_spans(text: str, parts) -> list[tuple[int, int]]:
    useful = sorted((s, e, t) for s, e, t in parts if t in _ADDR_USEFUL)
    if not useful:
        return []
    clusters: list[list[int]] = []
    for start, end, _ in useful:
        if clusters and _ADDR_GAP_OK.match(text[clusters[-1][1]:start]):
            clusters[-1][1] = max(clusters[-1][1], end)
        else:
            clusters.append([start, end])
    result = []
    for start, end in clusters:
        tail = _ADDR_HOUSE_TAIL.match(text[end:end + 60])
        if tail:
            end += tail.end()
        segment = text[start:end]
        count = sum(1 for s, e, _ in useful if s >= start and e <= end)
        has_street = any(
            t in {
                "улица", "переулок", "площадь", "проспект", "бульвар", "шоссе",
                "набережная", "проезд",
            }
            for s, e, t in useful if s >= start and e <= end
        )
        if (has_street and re.search(r"\d", segment)) or count >= 3:
            result.append((start, end))
    return result


def _extend_city_prefix(text: str, spans):
    result = []
    for start, end in spans:
        prefix = text[max(0, start - 70):start]
        match = re.search(r"(?<![А-ЯЁа-яё])([А-ЯЁ][а-яё\-]+)\s*,\s*$", prefix)
        shift = len(prefix) - match.start(1) if match else 0
        if match and "Geox" in _grammemes(match.group(1)) and start - shift >= 0:
            start = max(0, start - shift)
        result.append((start, end))
    return result


def address_spans(text: str, parts):
    spans = _regex_address_spans(text) + _extractor_address_spans(text, parts)
    return _extend_city_prefix(text, spans)


# ----------------------------------------------------------------------------- сборка ответа


def detect(text: str) -> list[tuple[int, int, str, int]]:
    doc, parts = _natasha_doc(text)
    candidates: list[tuple[int, int, str, int]] = []

    def add(spans, label: str, priority: int):
        for start, end in spans:
            if start < end:
                candidates.append((start, end, label, priority))

    add(email_spans(text), "EMAIL", 90)
    add(phone_spans(text), "ТЕЛЕФОН", 85)
    add(account_spans(text), "СЧЕТ", 80)
    add(card_spans(text), "КАРТА", 78)
    add(inn_spans(text), "ИНН", 76)
    add(snils_spans(text), "СНИЛС", 74)
    add(passport_spans(text), "ПАСПОРТ", 72)
    add(date_spans(text), "ДАТА_РОЖДЕНИЯ", 60)
    addresses = address_spans(text, parts)
    add(addresses, "АДРЕС", 55)
    add(fio_spans(text, doc, parts), "ФИО", 40)
    return candidates


def _merge_and_resolve(text: str, candidates) -> list[tuple[int, int, str]]:
    address_spans_only = [(s, e) for s, e, label, _ in candidates if label == "АДРЕС"]
    filtered = []
    for start, end, label, priority in candidates:
        if label == "ФИО" and any(not (end <= a or start >= b) for a, b in address_spans_only):
            continue
        filtered.append((start, end, label, priority))
    filtered.sort(key=lambda item: (item[0], -(item[1] - item[0]), -item[3]))
    chosen: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, label, _ in filtered:
        if start >= last_end:
            chosen.append((start, end, label))
            last_end = end
    merged: list[tuple[int, int, str]] = []
    for start, end, label in chosen:
        if merged and merged[-1][2] == label and not TOKEN_RE.search(text[merged[-1][1]:start]):
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), label)
        else:
            merged.append((start, end, label))
    return merged


def mask(text: str) -> dict:
    spans = _merge_and_resolve(text, detect(text))
    numbering: dict[tuple[str, str], int] = {}
    counters: dict[str, int] = {}
    pieces: list[str] = []
    replacements: list[dict[str, str]] = []
    position = 0
    for start, end, label in spans:
        original = text[start:end]
        key = (label, original)
        if key not in numbering:
            counters[label] = counters.get(label, 0) + 1
            numbering[key] = counters[label]
        placeholder = f"[{label}_{numbering[key]}]"
        pieces.append(text[position:start])
        pieces.append(placeholder)
        replacements.append({"placeholder": placeholder, "original": original})
        position = end
    pieces.append(text[position:])
    return {"masked_text": "".join(pieces), "replacements": replacements}


def unmask(mapping: dict, reply: str) -> dict:
    for placeholder, value in mapping.items():
        reply = reply.replace(placeholder, value)
    return {"text": reply}


def solve(task_input: str) -> str:
    task = json.loads(task_input)
    if task["task"] == "mask":
        return json.dumps(mask(task["text"]), ensure_ascii=False)
    return json.dumps(unmask(task["mapping"], task["reply"]), ensure_ascii=False)


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    print(json.dumps({"answer": solve(payload["input"])}, ensure_ascii=False))