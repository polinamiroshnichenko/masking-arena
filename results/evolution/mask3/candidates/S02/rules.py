"""Rules + natasha NER + pymorphy2 hybrid for the mask task (no LLM calls).

Pipeline: compact the text (strip spaces around punctuation, keeping a map back to
the original offsets), then run independent detectors, resolve overlaps by
priority, and emit placeholders.  Detectors are context sensitive: structural
numbers are classified by digit length/grouping and nearby cue words; dates are
masked only when a birth-date cue (or table adjacency to SNILS) is present;
addresses require a street keyword, a known-settlement name, or a strong
"street + house" shape; person names come from pymorphy2 dictionaries
(Name/Surn/Patr), initials patterns, context cues and natasha PER spans.
"""
from __future__ import annotations

import collections
import inspect
import re

# pymorphy2 0.9.1 calls inspect.getargspec, removed in Python 3.11+.
if not hasattr(inspect, "getargspec"):  # pragma: no cover - environment shim
    def _getargspec(func):
        spec = inspect.getfullargspec(func)
        return spec.args, spec.varargs, spec.varkw, spec.defaults

    inspect.getargspec = _getargspec  # pyright: ignore[reportAttributeAccessIssue]

try:  # pragma: no cover - depends on the runner image
    import pymorphy2  # pyright: ignore[reportMissingImports]
    _MORPH = pymorphy2.MorphAnalyzer()
except Exception:  # pragma: no cover
    _MORPH = None

_NATASHA = None
_NATASHA_FAILED = False


def _natasha_models():
    global _NATASHA, _NATASHA_FAILED
    if _NATASHA is not None or _NATASHA_FAILED:
        return _NATASHA
    try:  # pragma: no cover - depends on the runner image
        from natasha import (  # pyright: ignore[reportMissingImports]
            NewsEmbedding,
            NewsNERTagger,
            Segmenter,
        )

        _NATASHA = (Segmenter(), NewsNERTagger(NewsEmbedding()))
    except Exception:
        _NATASHA_FAILED = True
        _NATASHA = None
    return _NATASHA


# --------------------------------------------------------------------------
# text compaction: remove spaces around punctuation but keep an offset map

_SPACE = " \t\xa0"
_PUNCT = set(".,;:!?()[]{}«»\"'№/-–—‑")


def compact(text: str):
    out, pos = [], []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in _SPACE:
            j = i
            while j < n and text[j] in _SPACE:
                j += 1
            prev = out[-1] if out else ""
            nxt = text[j] if j < n else ""
            if (prev and prev in _PUNCT) or (nxt and nxt in _PUNCT):
                i = j
                continue
            out.append(" ")
            pos.append(i)
            i = j
            continue
        out.append(ch)
        pos.append(i)
        i += 1
    return "".join(out), pos


class _Ctx:
    def __init__(self, text):
        self.text = text
        self.ctext, self.cmap = compact(text)
        # length-preserving lower-case copy for cue / dictionary matching
        self.low = self.ctext.lower().replace("ё", "е")
        self.spans = []  # (start, end, label) in ORIGINAL coordinates

    def add(self, s, e, label):
        if e <= s or s < 0 or e > len(self.ctext):
            return
        a = self.cmap[s]
        b = self.cmap[e - 1] + 1
        if b > a:
            self.spans.append((a, b, label))


PRIORITY = {
    "EMAIL": 100,
    "ПАСПОРТ": 95,
    "ДАТА_РОЖДЕНИЯ": 90,
    "СЧЕТ": 85,
    "КАРТА": 85,
    "СНИЛС": 84,
    "ИНН": 84,
    "ТЕЛЕФОН": 80,
    "АДРЕС": 70,
    "ФИО": 60,
}


def resolve(spans):
    """Greedy non-overlapping selection; longer span wins on equal start."""
    ordered = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]), -PRIORITY.get(s[2], 0)))
    out, last = [], -1
    for s in ordered:
        if s[0] >= last:
            out.append(s)
            last = s[1]
    return out


# --------------------------------------------------------------------------
# cues

PHONE_CUE = re.compile(
    r"(?i)(?:\bтел\b|\bтел\.|\bтелефон|телеф|моб\.?|мобильн|звон|звони|связ[аья]|"
    r"контакт|факс|смс|whatsapp|ватсап|\bcall\b|\bphone\b|доб\.?\s*\d)"
)
INN_CUE = re.compile(r"(?i)(?<![а-яёa-z])инн(?![а-яёa-z])")
SNILS_CUE = re.compile(r"(?i)(снилс|страхов(?:ой|ого|ое)\s+(?:номер|свидетельств))")
NAME_CUE_BEFORE = re.compile(
    r"(?i)(?:author|co-authored-by|reviewed-by|approved\s+by|my\s+name\s+is|"
    r"name\s*:|меня\s+зовут|зовут|подпис[ьи]|фио|ф\.?\s?и\.?\s?о\.?|"
    r"уважением|regards|получател|курьер|клиент|оператор|гражданин|гражданк|"
    r"гр\.|заявител|представител|доверенное\s+лицо|ответственн|составил|"
    r"подписал|пациент|сотрудник|работник|директор|бухгалтер|менеджер|"
    r"администратор|водител|врач|специалист|жив[её]т|прожива|"
    r"писал|пишет|звонил|звонила|обращени[ея]\s+от)\s*:?\s*$"
)
NAME_CONTEXT_PREV_WORD = {
    "курьер", "курьера", "курьеру", "гражданин", "гражданка", "гражданина",
    "гражданки", "получатель", "получателя", "клиент", "клиента", "оператор",
    "оператора", "пациент", "пациента", "сотрудник", "сотрудника", "работник",
    "водитель", "водителя", "врач", "врача", "директор", "директора",
    "бухгалтер", "бухгалтера", "менеджер", "менеджера", "администратор",
    "администратора", "представитель", "представителя", "заявитель",
    "заявителя", "ответственный", "ответственного", "управляющий",
    "управляющего", "специалист", "специалиста", "от", "для", "прошу",
}

ADDRESS_CUE = re.compile(
    r"(?i)(адрес|по\s+адресу|прожива|жив[её]т|живет|зарегистрирован|"
    r"доставить|доставк|забират|находит|расположен|офис|склад|курьер|"
    r"пункт\s+выдачи|маршрут|привез[её]т|привезет)"
)

DATE_NUM = re.compile(r"(?<!\d)(\d{2})\.(\d{2})\.(\d{4}|\d{2})(?!\d)(?!\.\d)")
DATE_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)(?!-\d)")
DOB_CUE_BEFORE = re.compile(
    r"(?i)(?:дата\s+рождени|дату\s+рождени|рождени[яею]|родил(?:ся|ась|ись)|"
    r"(?<![а-яё])г\.?\s*р\.?(?![а-яё])|(?<![а-яё])д\.?\s*р\.?(?![а-яё])|"
    r"(?<![а-яё])др(?![а-яё]))\s*:?\s*$"
)
DOB_CUE_BEFORE_LOOSE = re.compile(
    r"(?i)(?:дата\s+рождени|дату\s+рождени|рождени[яею]|родил(?:ся|ась|ись)|"
    r"(?<![а-яё])г\.?\s*р\.?(?![а-яё])|(?<![а-яё])д\.?\s*р\.?(?![а-яё])|"
    r"(?<![а-яё])др(?![а-яё]))"
)
DOB_CUE_AFTER = re.compile(r"(?i)^\s*(?:года\s+рождени|г\.?\s*р\.?(?![а-яё]))")


def _cue_before(rx, low, pos, window=90):
    return rx.search(low[max(0, pos - window):pos]) is not None


def _chorus_before(rx, low, pos, window=90):
    return rx.search(low[max(0, pos - window):pos])


# --------------------------------------------------------------------------
# email

_EMAIL_LOCAL = r"[A-Za-z0-9][A-Za-z0-9_%+\-]*(?:\.[A-Za-z0-9_%+\-]+)*"
_EMAIL_AT = r"(?:@|\[at\]|\(at\)|\s*собака\s*|\s*собачка\s*|\s+at\s+)"
_EMAIL_DOT = r"(?:\.|\[dot\]|\(dot\)|\bdot\b|точка)"
_EMAIL_DOMAIN = (
    rf"[A-Za-z0-9][A-Za-z0-9\-]*(?:{_EMAIL_DOT}[A-Za-z0-9\-]+)+"
)
EMAIL_RE = re.compile(
    rf"(?<![A-Za-z0-9_.%+\-])({_EMAIL_LOCAL}){_EMAIL_AT}({_EMAIL_DOMAIN})(?![A-Za-z0-9\-])",
    re.IGNORECASE,
)


def emails(ctx):
    for m in EMAIL_RE.finditer(ctx.ctext):
        text = m.group(0)
        if text.count("@") > 1:
            continue
        ctx.add(m.start(), m.end(), "EMAIL")


# --------------------------------------------------------------------------
# digit runs -> phone / snils / inn / card / account

_RUN = re.compile(r"(?<![\w])[+\d][\d \t\xa0\-‑–—()./]*\d(?![\w])")
_SNILS_GROUPS = re.compile(r"\d{3}[-\s]\d{3}[-\s]\d{3}[-\s]\d{2}")
_CARD_GROUPS = re.compile(r"\d{4}[-\s]\d{4}[-\s]\d{4}[-\s]\d{4}")
_INN_GROUPS = re.compile(r"\d{4}[-\s]\d{4}[-\s]\d{4}")


def _num_ctx(ctx, s, e, width=45):
    a = max(0, s - width)
    b = min(len(ctx.ctext), e + width)
    return ctx.low[a:b]


def digits_spans(ctx):
    for m in _RUN.finditer(ctx.ctext):
        raw = m.group(0).strip()
        digs = re.sub(r"\D", "", raw)
        if len(digs) < 6:
            continue
        s, e = m.start(), m.end()
        # trim leading/trailing separators that regex may have kept
        while s < e and ctx.ctext[s] in " \t\xa0()/-":
            s += 1
        while e > s and ctx.ctext[e - 1] in " \t\xa0()/-":
            e -= 1
        if s >= e:
            continue
        raw = ctx.ctext[s:e]
        digs = re.sub(r"\D", "", raw)
        near = _num_ctx(ctx, s, e)
        inn_cue = bool(INN_CUE.search(near))
        snils_cue = bool(SNILS_CUE.search(near))
        phone_cue = bool(PHONE_CUE.search(near))
        has_plus = "+" in raw
        n = len(digs)

        if n == 20:
            if digs.startswith("408"):
                ctx.add(s, e, "СЧЕТ")
            continue
        if n == 16:
            ctx.add(s, e, "КАРТА")
            continue
        if n == 12:
            if has_plus or (phone_cue and not inn_cue):
                ctx.add(s, e, "ТЕЛЕФОН")
            else:
                ctx.add(s, e, "ИНН")
            continue
        if n == 11:
            if snils_cue:
                ctx.add(s, e, "СНИЛС")
            elif _SNILS_GROUPS.search(raw):
                ctx.add(s, e, "СНИЛС")
            elif has_plus or phone_cue:
                ctx.add(s, e, "ТЕЛЕФОН")
            elif digs[0] == "8" or (digs[0] == "7" and digs[1] == "9"):
                ctx.add(s, e, "ТЕЛЕФОН")
            else:
                ctx.add(s, e, "СНИЛС")
            continue
        if n == 10:
            if inn_cue:
                ctx.add(s, e, "ИНН")
            elif phone_cue or has_plus or digs[0] == "9":
                ctx.add(s, e, "ТЕЛЕФОН")
            elif digs[0] == "7":
                ctx.add(s, e, "ТЕЛЕФОН")
            continue
        if n in (7, 8, 9, 13, 14, 15):
            if phone_cue and not inn_cue:
                ctx.add(s, e, "ТЕЛЕФОН")
            continue
        if n > 20:
            # long ids may contain a valid 20-digit account at the start
            if digs.startswith("408") and len(digs) <= 23:
                ctx.add(s, e, "СЧЕТ")


# --------------------------------------------------------------------------
# passport

_SERIES4 = re.compile(r"(?<!\d)(\d{2})\s*[-\s]?\s*(\d{2})(?!\d)")
_NUM6 = re.compile(r"(?<!\d)(\d{6})(?!\d)")
_NUM10 = re.compile(r"(?<!\d)(\d{10})(?!\d)")
_SERIES_LATIN = re.compile(r"(?<![\w])([IVX]{1,4})\s+(\d{2})(?!\d)")
PASS_CUE = re.compile(r"(?i)(паспорт|паспортн|серия|серию|серии|номер\s+документа|документа)")
PASS_STRONG_CUE = re.compile(r"(?i)(паспорт|паспортн)")
PASS_BAD = re.compile(r"(?i)(квитанц|бланк|не\s+паспорт)")


def passports(ctx):
    c, low = ctx.ctext, ctx.low
    # "серия X номер Y" and "X № Y" pairs, 4+6 digits
    for num in _NUM6.finditer(c):
        a, b = num.start(), num.end()
        best = None
        for ser in _SERIES4.finditer(c, max(0, a - 45), a):
            gap = c[ser.end():a]
            if not re.fullmatch(r"[\s,;:№Nn.\-]*", gap):
                continue
            if not (PASS_CUE.search(low[max(0, ser.start() - 30):ser.start()])
                    or PASS_CUE.search(low[b:b + 30])
                    or re.search(r"(?:серия|номер|№)", low[max(0, ser.start() - 12):ser.start()])
                    or re.search(r"(?:номер|№)", low[b:b + 20])):
                continue
            best = (ser.start(), ser.end(), b, gap)
        if best:
            s, ser_end, e, gap = best
            if PASS_BAD.search(low[max(0, s - 60):min(len(low), e + 60)]):
                continue
            # mask series and number separately when words sit between them
            if re.search(r"[А-Яа-яЁёA-Za-z]", gap):
                ctx.add(s, ser_end, "ПАСПОРТ")
                ctx.add(a, b, "ПАСПОРТ")
            else:
                ctx.add(s, e, "ПАСПОРТ")
            continue
        # number alone with a strong passport cue right before
        if PASS_STRONG_CUE.search(low[max(0, a - 35):a]) or re.search(
                r"(?:номер\s+документа|документ[а-я]*\s*[:№]?)\s*$", low[max(0, a - 35):a]):
            if not PASS_BAD.search(low[max(0, a - 60):b + 40]):
                ctx.add(a, b, "ПАСПОРТ")

    # series alone with "серия" cue
    for ser in _SERIES4.finditer(c):
        s, e = ser.start(), ser.end()
        pre = low[max(0, s - 30):s]
        if re.search(r"(?:серия|серию|серии)\s*[-:]?\s*$", pre):
            if not PASS_BAD.search(low[max(0, s - 60):e + 40]):
                ctx.add(s, e, "ПАСПОРТ")
        elif re.search(r"(?:паспорт)\s*[-:]?\s*$", pre):
            if not PASS_BAD.search(low[max(0, s - 60):e + 40]):
                ctx.add(s, e, "ПАСПОРТ")
    # foreign series like "IV 11"
    for m in _SERIES_LATIN.finditer(c):
        pre = low[max(0, m.start() - 25):m.start()]
        if re.search(r"(?:серия|паспорт)\s*[-:]?\s*$", pre):
            ctx.add(m.start(), m.end(), "ПАСПОРТ")

    # 10-digit single-span passport (series+number merged)
    for m in _NUM10.finditer(c):
        s, e = m.start(), m.end()
        window = low[max(0, s - 40):min(len(low), e + 30)]
        if PASS_CUE.search(window) and not PASS_BAD.search(low[max(0, s - 50):e + 50]):
            ctx.add(s, e, "ПАСПОРТ")


# --------------------------------------------------------------------------
# date of birth

def _valid_date(d, m, y):
    if not (1 <= int(m) <= 12 and 1 <= int(d) <= 31):
        return False
    if len(y) == 4:
        return 1900 <= int(y) <= 2025
    return True


def _date_ok(ctx, s, e):
    low = ctx.low
    if _cue_before(DOB_CUE_BEFORE, low, s, 110):
        return True
    if _cue_before(DOB_CUE_BEFORE_LOOSE, low, s, 110):
        return True
    after = low[e:min(len(low), e + 40)]
    if DOB_CUE_AFTER.search(after):
        return True
    if re.search(r"^\s*года\s+рождени", after):
        return True
    if re.search(r"снилс|страхов", after[:45]):
        return True
    return False


_WORD_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-]*")
_MONTH = re.compile(
    r"^(?:январ[яье]?|феврал[яье]?|март[ае]?|апрел[яье]?|ма[йя]|июн[яье]?|"
    r"июл[яье]?|август[ае]?|сентябр[яье]?|октябр[яье]?|ноябр[яье]?|декабр[яье]?)$"
)
_NUM_PREFIX = (
    "од", "дв", "тр", "чет", "пят", "шест", "сем", "вос", "девят", "десят",
    "одиннадцат", "двенадцат", "тринадцат", "четырнадцат", "пятнадцат",
    "шестнадцат", "семнадцат", "восемнадцат", "девятнадцат", "двадцат",
    "тридцат", "сорок", "пятдесят", "пятидесят", "шестдесят", "шестидесят",
    "семдесят", "семидесят", "восемдесят", "восьмидесят", "девяност",
    "сто", "ста", "тысяч", "две", "двух", "трех", "трёх", "четырех",
    "четырёх", "сот",
)


def _is_numword(w):
    w = w.lower().replace("ё", "е")
    return any(w.startswith(p) for p in _NUM_PREFIX)


def _word_tokens(ctext):
    return [(m.start(), m.end(), m.group(0)) for m in _WORD_TOKEN.finditer(ctext)]


def dates(ctx):
    c, low = ctx.ctext, ctx.low
    for rx in (DATE_NUM, DATE_ISO):
        for m in rx.finditer(c):
            g = m.groups()
            if rx is DATE_NUM:
                if not _valid_date(g[0], g[1], g[2]):
                    continue
            else:
                if not _valid_date(g[2], g[1], g[0]):
                    continue
            if _date_ok(ctx, m.start(), m.end()):
                ctx.add(m.start(), m.end(), "ДАТА_РОЖДЕНИЯ")

    # dates written in words: "<day words> <month> <year words> года"
    toks = _word_tokens(c)
    used = set()
    for i, (_, _, w) in enumerate(toks):
        if not _MONTH.match(w.lower()):
            continue
        left = i
        while left - 1 >= 0 and _is_numword(toks[left - 1][2]):
            left -= 1
        right = i + 1
        seen_year_word = False
        while right < len(toks) and right - i <= 7:
            tw = toks[right][2].lower()
            if tw in ("года", "год"):
                break
            if _is_numword(tw):
                seen_year_word = True
                right += 1
                continue
            break
        if right >= len(toks) or toks[right][2].lower() not in ("года", "год"):
            continue
        if not seen_year_word:
            continue
        start = toks[left][0]
        end = toks[right][1]
        after = low[end:end + 25]
        if (_cue_before(DOB_CUE_BEFORE_LOOSE, low, start, 110)
                or DOB_CUE_AFTER.search(after)
                or re.search(r"^\s*рождения", after)
                or re.search(r"снилс|страхов", low[end:end + 50])):
            key = (start, end)
            if key not in used:
                used.add(key)
                ctx.add(start, end, "ДАТА_РОЖДЕНИЯ")


# --------------------------------------------------------------------------
# address

_PLACES = set()
_PLACE_STEMS = set()


def _load_places():
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "places.txt")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                name = line.strip().lower().replace("ё", "е")
                if not name:
                    continue
                _PLACES.add(name)
                for cut in ("а", "я", "ый", "ий", "ой", "ая", "ое", "ые"):
                    if name.endswith(cut) and len(name) - len(cut) >= 3:
                        _PLACE_STEMS.add(name[: -len(cut)])
    except OSError:
        pass


_load_places()

_GEO_MARK = re.compile(
    r"(?i)^(?:г|гор|город|пос|пгт|дер|с|респ|республика|ст|станица|"
    r"х|хутор)\.?(?:\s|$)"
)
_GEO_PARTS = re.compile(
    r"(?i)(край|област|обл\.|район|р-н|округ|республик|респ\.)"
)
_GEO_WORDS_SET = {
    "г", "гор", "город", "городе", "города", "пос", "поселок", "посёлок",
    "поселке", "пгт", "дер", "деревня", "деревне", "село", "селе", "с",
    "респ", "республика", "республики", "край", "края", "область",
    "области", "обл", "район", "районе", "района", "р-н", "округ",
    "округе", "городской", "городского", "городском", "им", "станица",
    "станице", "хутор", "аул", "ауле", "рп", "рабочий", "рабочем",
    "микрорайон", "мкр", "россия", "россии", "рф", "российская",
    "федерация",
}


def _word_is_place(w):
    if len(w) < 3:
        return False
    if w in _PLACES:
        return True
    for k in range(len(w) - 1, 2, -1):
        if w[:k] in _PLACES or w[:k] in _PLACE_STEMS:
            return True
    return False


def _looks_place(seg):
    s = seg.strip(" .,;:()[]«»\"'")
    s = re.sub(r"(?i)^(?:г|гор|город|пос|пгт|дер|с)\.?\s+", "", s)
    if not s:
        return False
    words = re.findall(r"[а-яёa-z\-]+", s.lower().replace("ё", "е"))
    if not words:
        return False
    return any(_word_is_place(w) for w in words[:3])


def _trim_geo_seg(seg):
    """Return (offset, text) with address cue words cut off the segment front."""
    off = 0
    rest = seg
    idx = seg.rfind(":")
    if idx >= 0:
        off = idx + 1
        rest = seg[off:]
    m = re.match(
        r"(?i)^\s*((?:(?:проживает|проживающий|проживающая|проживаю|"
        r"жив[её]т|зарегистрирован[а]?|прописан[а]?|адрес|адресу|место|"
        r"места|доставки|доставка|находится|расположен[а]?|офис|склад|"
        r"по|на|в|от|для|и)\s+)+)(\S.*)$",
        rest,
    )
    if m:
        off += m.start(2)
        rest = m.group(2)
    lead = len(rest) - len(rest.lstrip())
    return off + lead, rest.strip()


def _is_geo_seg(seg):
    s = seg.strip(" .,;:()[]«»\"'")
    if not s:
        return False
    if re.fullmatch(r"\d{6}", s):
        return True
    if re.fullmatch(r"(?i)индекс\s*\d{6}", s):
        return True
    if _GEO_MARK.match(s):
        return True
    if re.search(r"(?i)(?:город|гор\.)", s):
        return True
    if _GEO_PARTS.search(s):
        return True
    words = re.findall(r"[а-яёa-z\-]+", s.lower().replace("ё", "е"))
    if not words:
        return False
    return all(w in _GEO_WORDS_SET or _word_is_place(w) for w in words)


_WORD = r"[А-ЯЁA-Zа-яёa-z][А-ЯЁA-Zа-яёa-z0-9\-]*"
_NOT_TAIL = (
    r"(?!(?:д|дом|кв|квартира|корп|корпус|стр|строение|оф|офис|подъезд|"
    r"пом|помещение|эт|этаж)(?:[.\s]|$))"
)
_STR_NAME = rf"{_WORD}(?:\s+{_NOT_TAIL}{_WORD}){{0,3}}"
_NUM = r"\d+[А-ЯЁа-яёA-Za-z]?(?:\s*[/\-]\s*\d+[А-ЯЁа-яёA-Za-z]?)?"
_TAIL_UNIT = (
    rf"(?:(?:(?:кв|квартира|квартиру|квартире|корп|корпус|стр|строение|"
    rf"подъезд|оф|офис|пом|помещение)(?![а-яёa-z])|кв\.|корп\.|стр\.|оф\.|пом\.)"
    rf"\s*\.?\s*№?\s*{_NUM}|(?:литера|лит\.)\s*[А-ЯЁA-Z])"
)
_TAIL = rf"(?:\s*,?\s*{_TAIL_UNIT})*"

_STREET_KW = re.compile(
    r"(?<![\w])(?:улица|улице|улицы|улицу|ул\.|проспект|просп\.|пр-?кт\.|"
    r"пр\.|переулок|переулке|пер\.|набережная|набережной|наб\.|шоссе|ш\.|"
    r"бульвар|бульваре|бул\.|б-р\.|тракт|тракте|площадь|площади|пл\.|"
    r"проезд|проезде|тупик|туп\.|микрорайон|мкр\.|аллея|аллее|линия|"
    r"линии|квартал|станция|"
    r"ул(?![а-яёa-z])|просп(?![а-яёa-z])|пр-?кт(?![а-яёa-z])|"
    r"пр-т(?![а-яёa-z])|наб(?![а-яёa-z])|бул(?![а-яёa-z])|"
    r"пл(?![а-яёa-z])|пер(?![а-яёa-z])|ш(?![а-яёa-z]))",
    re.IGNORECASE,
)
# street keyword followed by a name and (optionally) a house/apartment tail
_KW_ADDR = re.compile(
    rf"{_STREET_KW.pattern}\s*{_STR_NAME}"
    rf"(?:\s*,?\s*(?:д\.|дом|д(?![а-яёa-z]))\s*№?\s*{_NUM}|\s+{_NUM}|\s*,\s*{_NUM})?{_TAIL}",
    re.IGNORECASE,
)

_SEG = re.compile(r"[^,;\n]+")
_SUFFIX = re.compile(
    r"(?i)(?:ов|ев|ёв|ин|ын|ский|цкий|ская|цкая|ское|ской|цкой|ого|его|ому|"
    r"ему|ым|им|ой|ый|ий|ая|яя|ое|ее|ых|их|овск|евск|инск|енко|ук|юк|чук|"
    r"ко|дзе|швили|ян|янц)$"
)
_TAIL_SEG = re.compile(
    rf"^\s*{_TAIL_UNIT}\s*$", re.IGNORECASE
)
_HOUSE_SEG = re.compile(
    rf"^\s*(?:(?:д\.|дом|д(?![а-яёa-z]))\s*№?\s*)?({_NUM})\s*$", re.IGNORECASE
)


def _street_like(words):
    if not words:
        return False
    first = words[0]
    if first[:1].isupper():
        return True
    return bool(_SUFFIX.search(words[-1]))


def _extend_back(ctx, start):
    c = ctx.ctext
    while start > 0:
        pre = c[:start].rstrip(" ,;")
        m = re.search(r"(?:^|[,;])([^,;\n]*)$", pre)
        if not m or not m.group(1).strip():
            break
        seg = m.group(1)
        off, trimmed = _trim_geo_seg(seg)
        if _is_geo_seg(trimmed):
            start = m.start(1) + off
        else:
            break
    return start


def _extend_fwd_tail(ctx, end):
    c = ctx.ctext
    for m in _SEG.finditer(c, end + 1):
        seg = m.group(0)
        if seg.startswith(","):
            seg2 = seg[1:]
        else:
            seg2 = seg
        if _TAIL_SEG.match(seg2):
            end = m.end()
        else:
            break
    return end


def addresses(ctx):
    c, low = ctx.ctext, ctx.low
    # 1) keyword addresses
    for m in _KW_ADDR.finditer(c):
        s, e = _extend_back(ctx, m.start()), _extend_fwd_tail(ctx, m.end())
        ctx.add(s, e, "АДРЕС")

    # 2) segment-driven patterns: CITY, STREET HOUSE / STREET HOUSE
    segs = [(m.start(), m.end(), m.group(0)) for m in _SEG.finditer(c)]
    for i, (s0, e0, seg) in enumerate(segs):
        seg_s = seg.strip()
        if not seg_s:
            continue
        # explicit house segment after a street-only segment
        if i + 1 < len(segs):
            nxt = segs[i + 1][2].strip()
            words = re.findall(r"[А-ЯЁA-Zа-яёa-z][А-ЯЁA-Zа-яёa-z0-9\-]*", seg_s)
            mh = _HOUSE_SEG.match(nxt)
            if mh and _street_like(words) and 1 <= len(words) <= 3:
                house = mh.group(1)
                explicit = bool(re.match(r"(?i)\s*(?:д\.|дом)\b", nxt))
                strong = explicit or bool(re.search(r"[/\-]", house)) or bool(
                    re.search(r"\d[А-ЯЁа-яёA-Za-z]", house)
                )
                cue = ADDRESS_CUE.search(low[max(0, s0 - 110):min(len(low), segs[i + 1][1] + 110)])
                place_before = i > 0 and _is_geo_seg(segs[i - 1][2])
                if strong or cue or place_before:
                    start = _extend_back(ctx, s0)
                    end = _extend_fwd_tail(ctx, segs[i + 1][1])
                    ctx.add(start, end, "АДРЕС")
                    continue
        # same segment: STREET NUMBER / STREET дом NUMBER / STREET N-N
        m_same = re.match(
            rf"^\s*({_STR_NAME})\s*,?\s+(?:(?:д\.|дом)\s*№?\s*)?({_NUM})\s*$",
            seg_s,
            re.IGNORECASE,
        )
        if m_same:
            street, house = m_same.group(1), m_same.group(2)
            words = re.findall(r"[А-ЯЁA-Zа-яёa-z][А-ЯЁA-Zа-яёa-z0-9\-]*", street)
            explicit = bool(re.search(r"(?i)(?:д\.|дом)", seg_s))
            strong = explicit or bool(re.search(r"[/\-]", house)) or bool(
                re.search(r"\d[А-ЯЁа-яёA-Za-z]", house)
            )
            cue = ADDRESS_CUE.search(low[max(0, s0 - 110):min(len(low), e0 + 110)])
            place_before = i > 0 and _is_geo_seg(segs[i - 1][2])
            if _street_like(words) and (strong or cue or place_before):
                start = _extend_back(ctx, s0)
                end = _extend_fwd_tail(ctx, e0)
                ctx.add(start, end, "АДРЕС")

    # 2b) "Street 10-25" / "Street 10/2" inside an address-like context
    house_hyph = re.compile(
        r"(?<![\w])([А-ЯЁA-Z][А-ЯЁA-Zа-яёa-z\-]+"
        r"(?:\s+[А-ЯЁA-Z][А-ЯЁA-Zа-яёa-z\-]+)?)\s*,?\s+"
        r"(\d{1,4}[А-ЯЁа-яёA-Za-z]?\s*[/\-]\s*\d{1,4}[А-ЯЁа-яёA-Za-z]?)(?![\w])"
    )
    for m in house_hyph.finditer(c):
        s, e = m.start(1), m.end(2)
        if ADDRESS_CUE.search(low[max(0, s - 110):min(len(low), e + 110)]):
            e = _extend_fwd_tail(ctx, e)
            start = _extend_back(ctx, s)
            ctx.add(start, e, "АДРЕС")

    # 3) standalone house mentions in clearly address-like contexts
    for m in re.finditer(
        rf"(?i)(?:^|[^\w])((?:д\.|дом|доме|дому|квартира|квартире|квартиру|"
        rf"здание|здании|офис|оф\.)\s*№?\s*{_NUM})(?![\w])",
        c,
    ):
        s, e = m.start(1), m.end(1)
        cue = ADDRESS_CUE.search(low[max(0, s - 120):min(len(low), e + 120)])
        if cue:
            ctx.add(s, e, "АДРЕС")


# --------------------------------------------------------------------------
# person names

_INITIALS = r"[А-ЯЁA-Z]\.(?:\s*[А-ЯЁA-Z]\.)?"
_NAME_STOP = {
    "инн", "снилс", "омс", "кпп", "огрн", "огрнип", "паспорт", "паспортные",
    "серия", "номер", "документ", "россия", "россии", "рф", "москва",
    "московская", "московской", "область", "области", "край", "края",
    "район", "районе", "округ", "республика", "республики", "город",
    "городе", "улица", "улице", "улицы", "проспект", "переулок",
    "набережная", "шоссе", "бульвар", "площадь", "проезд", "тупик",
    "микрорайон", "аллея", "линия", "квартал", "станция", "дом", "дома",
    "доме", "квартира", "квартире", "корпус", "строение", "офис",
    "помещение", "этаж", "ао", "ооо", "пао", "зао", "оао", "ип",
    "господин", "госпожа", "товарищ", "гражданин", "гражданка", "врач",
    "доктор", "профессор", "академик", "синдром", "болезнь", "болезни",
    "закон", "теорема", "университет", "институт", "театр", "музей",
    "премия", "орден", "медаль", "тракт", "мая", "марта", "апреля", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
    "января", "февраля", "слава", "тема", "лист", "машина", "брак",
    "страховой", "ано", "илизарову", "илизарова", "сеченова", "баумана",
    "ломоносова", "толстого", "гагарина", "курчатова", "менделеева",
    "бехтерева", "пирогова", "чайковского", "шипова", "погребщикова",
    "ярилена", "гоменюка", "интегра", "гранит", "уралмет", "домстрой",
    "альфа-трейд", "паркинсона", "марфана", "туретта", "иценко",
    "кушинга", "фалло", "виллебранда", "наполеон", "чехова", "ленина",
    "пушкина", "королёва", "королева", "полевая", "садовая", "лесная",
    "заречная", "новая", "центральная", "школьная", "молодёжная",
    "молодежная", "советская", "мира", "победы", "юбилейная",
    "ул", "ул.", "пр", "просп", "пер", "наб", "ш", "д", "кв", "корп",
    "стр", "г", "гор", "п", "пос", "обл", "р-н", "мкр", "пр-т", "пр-кт",
}
_EPONYM_PREV = {
    "им", "имени", "синдром", "синдроме", "болезнь", "болезни",
    "закон", "теорема", "театре", "музей", "премия", "орден", "медаль",
    "улица", "улице", "улицы", "проспект", "переулок", "набережная",
    "шоссе", "бульвар", "площадь", "тракт", "аллея", "линия", "квартал",
    "станция", "город", "городе", "село", "посёлок", "поселок",
}
_GEO_NEXT = {
    "край", "края", "область", "области", "обл", "район", "районе",
    "округ", "республика", "республики", "город", "городе", "посёлок",
    "поселок", "село", "деревня", "улица", "улице", "проспект",
    "переулок", "набережная", "шоссе", "бульвар", "площадь", "проезд",
    "тупик", "микрорайон", "аллея", "линия", "квартал", "станция",
}
_PATR_SUFFIX = re.compile(
    r"(?i)(?:ович|евич|ьевич|овна|евна|ьевна|ична|инична|овнична)$"
)
_LATIN_WORD = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")
_LATIN_STOP = {
    "the", "and", "for", "with", "from", "to", "subject", "date", "email",
    "phone", "tel", "call", "kind", "regards", "best", "hello", "dear",
    "thanks", "thank", "you", "my", "name", "is", "author", "reviewed",
    "approved", "by", "co", "authored", "hi", "sincerely", "ceo",
    "manager", "director", "company", "bank", "street", "avenue", "floor",
    "piso", "office", "mail", "ru", "com", "org", "net",
    "passport", "passport:", "series", "number", "document", "id", "birth",
    "address", "citizen", "visa", "issued", "code", "card", "account",
    "client", "customer", "recipient", "sender", "signature",
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
    "project", "order", "orders", "details", "payment", "payments",
    "invoice", "total", "amount", "price", "delivery", "limited", "group",
    "service", "services", "support", "department",
    "documents", "contract", "report", "status", "error",
    "warning", "info", "version", "update", "system", "data", "user",
    "login", "password", "request", "response", "message", "fwd", "re",
    "cc", "bcc", "sent", "received", "please", "attached",
    "attachment", "note", "notes", "comment", "comments", "page", "file",
    "files", "test", "example", "sample", "value", "full",
    "first", "last", "middle", "male", "female",
}


_HOMONYM_NAMES = {
    "вера", "веры", "вере", "веру", "верой", "надежда", "надежды", "надежде",
    "надежду", "надеждой", "роза", "розы", "розе", "розу", "розой", "майя",
    "майи", "майе", "майю", "майей", "любовь", "любви", "любовью", "слава",
    "славы", "славе", "славу", "славой", "тема", "темы", "теме", "тему",
    "темой", "роман", "романа", "роману", "романом", "романе", "лилия",
    "лилии", "лилию", "лилией", "лев", "льва", "льву", "львом", "льве",
    "соня", "сони", "соню", "соней", "марк", "марка", "марку", "марком",
}


def _name_info(low):
    if _MORPH is None:
        return None
    ps = _MORPH.parse(low)
    if not ps:
        return None
    has = {"Name": False, "Surn": False, "Patr": False}
    is_name = []
    for p in ps:
        cur = False
        for g in ("Name", "Surn", "Patr"):
            if g in p.tag:
                has[g] = True
                cur = True
        is_name.append(cur)
    has["top"] = any(g in ps[0].tag for g in ("Name", "Surn", "Patr"))
    has["all_name"] = bool(is_name) and all(is_name)
    return has


_LATIN_FIRST = {
    "alexander", "alexei", "alexey", "alex", "ivan", "sergei", "sergey",
    "dmitri", "dmitry", "mikhail", "nikolai", "nikolay", "pavel", "peter",
    "petr", "andrei", "andrey", "vladimir", "oleg", "igor", "maksim",
    "maxim", "artem", "artyom", "yuri", "yuriy", "roman", "denis", "anton",
    "kirill", "evgeny", "eugene", "natalia", "natalya", "olga", "elena",
    "irina", "anna", "maria", "mariya", "tatiana", "svetlana", "ekaterina",
    "katerina", "anastasia", "yulia", "julia", "galina", "lyudmila",
    "ludmila", "vera", "nadezhda", "marina", "oksana", "daria", "ksenia",
    "polina", "alina", "elizaveta", "viktoria", "victoria", "sofia",
    "sophia", "john", "michael", "david", "james", "robert", "william",
    "richard", "thomas", "daniel", "matthew", "mark", "paul", "george",
    "charles", "joseph", "andrew", "edward", "brian", "kevin", "ronald",
    "donald", "steven", "stephen", "kenneth", "anthony", "joshua",
    "nicolas", "nicholas", "sam", "tom", "bob", "bill", "jack", "harry",
    "oliver", "emma", "sophie", "lucy", "kate", "katherine", "elizabeth",
    "mary", "jennifer", "linda", "patricia", "barbara", "susan", "jessica",
    "sarah", "karen", "nancy", "lisa", "betty", "margaret", "sandra",
    "ashley", "kimberly", "emily", "donna", "michelle", "carol", "amanda",
    "melissa", "deborah", "stephanie", "rebecca", "sharon", "laura",
    "cynthia", "kathleen", "amy", "angela", "shirley", "brenda", "pamela",
    "nicole", "samantha", "christine", "helen", "debra", "rachel",
    "carolyn", "janet", "catherine", "heather", "diane", "ruth", "julie",
    "olivia", "joyce", "virginia", "kelly", "lauren", "christina", "joan",
    "evelyn", "judith", "megan", "cheryl", "andrea", "hannah", "martha",
    "jacqueline", "frances", "gloria", "ann", "teresa", "kathryn", "sara",
    "janice", "jean", "alice", "madison", "doris", "abigail", "judy",
    "grace", "denise", "amber", "marilyn", "beverly", "danielle",
    "theresa", "diana", "brittany", "natalie", "isabella", "charlotte",
    "rose", "alexis", "kayla", "dennis", "frank", "scott",
    "eric", "gregory", "samuel", "raymond", "patrick", "harold",
}
_LATIN_NAME_SUFFIX = re.compile(
    r"(?i)(?:ov|ova|ev|eva|in|ina|sky|skaya|skiy|enko|uk|yuk|ovich|evich|"
    r"ovna|evna|yan|yan|dze|shvili|chuk|ko)$"
)


def _latin_nameish(w):
    w = w.lower()
    if w in _LATIN_STOP or len(w) < 2:
        return False
    return w in _LATIN_FIRST or bool(_LATIN_NAME_SUFFIX.search(w))


def _cue_for_name(ctx, pos, tok_start, tok_end):
    low = ctx.low
    pre = low[max(0, tok_start - 45):tok_start]
    if NAME_CUE_BEFORE.search(pre):
        return True
    # previous word cue (e.g. "курьер Роза")
    m = re.search(r"([а-яёa-z\-]+)\s*$", pre)
    if m and m.group(1) in NAME_CONTEXT_PREV_WORD:
        return True
    return False


def names(ctx):
    c, low = ctx.ctext, ctx.low
    toks = []
    for m in _WORD_TOKEN.finditer(c):
        w = m.group(0)
        loww = w.lower().replace("ё", "е")
        info = _name_info(loww)
        is_latin = bool(_LATIN_WORD.match(w))
        toks.append({
            "s": m.start(), "e": m.end(), "w": w, "low": loww,
            "latin": is_latin, "info": info,
            "nameish": bool(info and (info["Name"] or info["Surn"] or info["Patr"])),
            "patr": bool(_PATR_SUFFIX.search(loww)),
        })

    n = len(toks)
    for i, t in enumerate(toks):
        if not (t["nameish"] or t["patr"]) or t["low"] in _NAME_STOP:
            continue
        loww = t["low"]
        # eponym / organisation guards
        prev_word = toks[i - 1]["low"] if i > 0 else ""
        next_word = toks[i + 1]["low"] if i + 1 < n else ""
        if prev_word in _EPONYM_PREV or next_word in _GEO_NEXT:
            continue

        # multi-token Russian name sequence
        j = i
        while j + 1 < n:
            nxt = toks[j + 1]
            strong_next = bool(
                (nxt["info"] and nxt["info"]["top"]) or nxt["patr"]
            )
            if strong_next and nxt["low"] not in _NAME_STOP \
                    and c[toks[j]["e"]:nxt["s"]].strip() == "":
                j += 1
            else:
                break
        if j > i:
            start, end = toks[i]["s"], toks[j]["e"]
            # include a preceding Latin first name ("Ronald Леонидович")
            if i > 0 and toks[i - 1]["latin"] and c[toks[i - 1]["e"]:start].strip() == "":
                start = toks[i - 1]["s"]
            # include a following Latin surname ("Alexander Юрьевич Petrov")
            if j + 1 < n and toks[j + 1]["latin"] and c[end:toks[j + 1]["s"]].strip() == "":
                end = toks[j + 1]["e"]
            ctx.add(start, end, "ФИО")
            continue

        # single token
        if t["latin"]:
            continue
        if loww in _NAME_STOP:
            continue
        capitalized = t["w"][:1].isupper()
        cue = _cue_for_name(ctx, t["s"], t["s"], t["e"])
        homonym = loww in _HOMONYM_NAMES
        if capitalized:
            if homonym and not cue:
                continue
            if t["info"] and (t["info"]["top"] or t["info"]["Patr"] or cue):
                ctx.add(t["s"], t["e"], "ФИО")
            elif t["patr"]:
                ctx.add(t["s"], t["e"], "ФИО")
        else:
            # lowercase names in chats/calls: require a cue, a patronymic
            # suffix, or an unambiguous name/surname parse
            if cue or t["patr"]:
                if not homonym or cue:
                    ctx.add(t["s"], t["e"], "ФИО")
            elif t["info"] and t["info"]["all_name"] and not homonym:
                ctx.add(t["s"], t["e"], "ФИО")

    # initials: "Фамилия И.О." and "И.О. Фамилия"
    init_rx = re.compile(
        rf"(?<![\w])(?:{_WORD}\s+{_INITIALS}|{_INITIALS}\s*{_WORD})(?![\w])"
    )
    for m in init_rx.finditer(c):
        txt = m.group(0)
        if not re.search(r"[А-ЯЁA-Z]\.", txt):
            continue
        words = re.findall(r"[А-ЯЁA-Zа-яёa-z][А-ЯЁA-Zа-яёa-z0-9\-]*", txt)
        if not words:
            continue
        if any(w.lower() in _NAME_STOP for w in words):
            continue
        if _EPONYM_PREV and re.search(
                r"(?i)(?:им|имени|синдром|болезн|закон|теорем|улиц|проспект|"
                r"переул|набережн|шоссе|бульвар|площад|тракт|аллея|линия|"
                r"квартал|станци)\s*$",
                low[max(0, m.start() - 40):m.start()]):
            continue
        ctx.add(m.start(), m.end(), "ФИО")

    # Latin name sequences and context-driven single Latin names
    latin_idx = [i for i, t in enumerate(toks) if t["latin"]]
    groups, cur = [], []
    for i in latin_idx:
        if cur and c[toks[cur[-1]]["e"]:toks[i]["s"]].strip() == "":
            cur.append(i)
        else:
            if cur:
                groups.append(cur)
            cur = [i]
    if cur:
        groups.append(cur)
    for g in groups:
        words = [toks[i]["w"] for i in g]
        lw = [w.lower() for w in words]
        cue = _cue_for_name(ctx, toks[g[0]]["s"], toks[g[0]]["s"], toks[g[0]]["e"])
        name_idx = [k for k, w in enumerate(lw) if _latin_nameish(w)]
        if not name_idx:
            continue
        if cue:
            ctx.add(toks[g[0]]["s"], toks[g[-1]]["e"], "ФИО")
            continue
        a, b = name_idx[0], name_idx[-1]
        # extend over one capitalised neighbour on each side (McDonald etc.)
        if a > 0 and words[a - 1][:1].isupper() and lw[a - 1] not in _LATIN_STOP:
            a -= 1
        if b + 1 < len(g) and words[b + 1][:1].isupper() and lw[b + 1] not in _LATIN_STOP:
            b += 1
        ctx.add(toks[g[a]]["s"], toks[g[b]]["e"], "ФИО")

    # natasha PER spans as an additional recall source
    models = _natasha_models()
    if models:
        try:  # pragma: no cover - depends on the runner image
            from natasha import Doc  # pyright: ignore[reportMissingImports]

            seg, ner = models
            doc = Doc(ctx.text)
            doc.segment(seg)
            doc.tag_ner(ner)
            for sp in doc.spans:
                if sp.type != "PER":
                    continue
                txt = ctx.text[sp.start:sp.end]
                words = re.findall(r"[А-Яа-яЁёA-Za-z\-]+", txt)
                if not words or all(w.lower() in _NAME_STOP for w in words):
                    continue
                ctx.add(sp.start, sp.end, "ФИО")
        except Exception:
            pass


# --------------------------------------------------------------------------
# public API

DETECTORS = (emails, digits_spans, passports, dates, addresses, names)


def find_spans(text):
    ctx = _Ctx(text)
    for det in DETECTORS:
        try:
            det(ctx)
        except Exception:
            # a broken detector must not kill the whole answer
            continue
    return resolve(ctx.spans)


def mask_text(text):
    spans = find_spans(text)
    counters = collections.Counter()
    out, reps, pos = [], [], 0
    for a, b, label in spans:
        counters[label] += 1
        ph = f"[{label}_{counters[label]}]"
        out.append(text[pos:a])
        out.append(ph)
        reps.append({"placeholder": ph, "original": text[a:b]})
        pos = b
    out.append(text[pos:])
    return {"masked_text": "".join(out), "replacements": reps}
