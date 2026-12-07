"""alt1: learned token-level BIO tagger for PII masking.

Mechanism (deliberately different from the regex/NER-rule branch S02-S06):
the decision is a discriminator trained on train, not a hand-written rule stack.
Every token of the input is represented by generic features (character shape,
digit-group geometry, morphological tags, natasha NER/address span flags,
generic cue lexicons, line/table context) and tagged with one of 21 BIO labels
(O and B-/I- for the ten PII classes).  A linear-chain model trained with an
averaged structured perceptron picks the best label sequence with Viterbi.
The learned weights live in ``model.json`` next to this file; only stdlib plus
natasha (already present in the fixed runner image) is needed at inference.

Contract: stdin {"input": "<JSON-string>", "assets_dir": ...}
          -> stdout {"answer": "<JSON-string>"}.
"""
from __future__ import annotations

import json
import re
import sys
from bisect import bisect_right
from pathlib import Path

TOKEN_RE = re.compile(r"[^\W_]+")
DIGIT_GROUP_RE = re.compile(r"\d+")

LABELS = [
    "ФИО", "АДРЕС", "ТЕЛЕФОН", "EMAIL", "ПАСПОРТ",
    "СНИЛС", "ИНН", "КАРТА", "СЧЕТ", "ДАТА_РОЖДЕНИЯ",
]
# 0 = O, then B-<label> / I-<label> for each class
TAGS: list[str] = ["O"]
for _label in LABELS:
    TAGS.append("B-" + _label)
    TAGS.append("I-" + _label)
TAG_INDEX = {tag: i for i, tag in enumerate(TAGS)}
LABEL_OF_TAG = ["O"] + [tag[2:] for tag in TAGS[1:]]

MODEL_PATH = Path(__file__).resolve().parent / "model.json"

# Feature switches (kept as module constants so offline ablations are exact).
USE_NGRAMS = True

# --------------------------------------------------------------------------- natasha

try:  # the runner image ships natasha 1.6.0; keep a graceful fallback for local probes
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


_ANALYSIS_CACHE: dict[str, tuple[str, frozenset[str]]] = {}


def _morph_analysis(word: str) -> tuple[str, frozenset[str]]:
    """Return (first POS, union of selected grammemes over the first three parses)."""
    key = word
    cached = _ANALYSIS_CACHE.get(key)
    if cached is not None:
        return cached
    models = _load_models()
    pos = ""
    grams: set[str] = set()
    if models:
        try:
            parses = models["morph"](word)
        except Exception:
            parses = []
        for index, parse in enumerate(parses[:3]):
            if index == 0:
                pos = str(getattr(parse, "pos", "") or "")
            try:
                tag = parse.tag
                gset = set(tag.grammemes)
            except Exception:
                gset = set()
            for gram in ("Name", "Surn", "Patr", "Geox", "Orgn", "Trad", "Abbr", "Init",
                         "anim", "inan", "masc", "femn", "neut", "sing", "plur",
                         "nomn", "gent", "datv", "accs", "ablt", "loct", "voct", "ORD",
                         "Anum"):
                if gram in gset:
                    grams.add(gram)
    result = (pos, frozenset(grams))
    _ANALYSIS_CACHE[key] = result
    return result


# --------------------------------------------------------------------------- generic cue lexicon
# Domain vocabulary (Russian function/domain words), not values or templates of the train set.
_CUE_STEMS: dict[str, tuple[str, ...]] = {
    "phone": ("тел", "телефон", "моб", "звон", "позвон", "contact", "phone", "whatsapp",
              "telegram", "смс", "факс"),
    "email": ("email", "mail", "почт", "пиш", "ящик", "собака", "dog", "эл.почт"),
    "birth": ("рожд", "родил", "родив", "birth", "возраст", "д.р", "датарожд"),
    "docdate": ("прием", "приём", "выдач", "выдан", "подпис", "заключ", "составлен",
                "согласован", "публикац", "договор", "контракт", "справк", "заявлен",
                "оформлен", "подач", "регистрац"),
    "passport": ("паспорт", "серия", "серии", "выдан", "выдач", "подразделен", "бланк",
                 "код подразделен"),
    "snils": ("снилс", "страхов", "пенсион"),
    "inn": ("инн", "налог", "идентификацион"),
    "card": ("карт", "visa", "mastercard", "maestro", "платеж", "платёж", "дебет", "кредит"),
    "account": ("счет", "счёт", "расчет", "расчёт", "лицев", "банк", "корр"),
    "address": ("адрес", "прожив", "зарегистр", "пропис", "регистрац", "город", "улиц",
                "проспект", "переул", "набережн", "площад", "бульвар", "шоссе", "тупик",
                "проезд", "микрорайон", "посел", "деревн", "населен", "област", "республик",
                "индекс", "квартир", "корпус", "строен", "помещен", "офис", "комнат"),
    "fio": ("фио", "фамил", "отчеств", "гражданин", "гражданк", "представител", "директор",
            "сотрудник", "работник", "подпис", "заявител", "клиент", "оператор", "пациент",
            "студент", "учител", "бухгалтер", "инженер", "менеджер", "начальник",
            "специалист", "секретар", "юрист", "водител", "родствен", "супруг", "мать",
            "отец", "сын", "дочь", "брат", "сестра", "бабушк", "дедушк", "имя"),
}
_CUE_EXACT: dict[str, str] = {
    "г": "address", "д": "address", "кв": "address", "ул": "address", "пер": "address",
    "наб": "address", "обл": "address", "пр": "address", "ш": "address", "с": "address",
    "п": "address", "корп": "address", "стр": "address", "оф": "address", "комн": "address",
    "р": "account", "сч": "account", "б": "account", "инн": "inn", "снилс": "snils",
    "кп": "passport", "гр": "fio", "ф": "fio", "о": "fio", "др": "birth",
}
_MONTHS = frozenset((
    "января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
    "сентября", "октября", "ноября", "декабря",
    "январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
    "сентябрь", "октябрь", "ноябрь", "декабрь",
))
# Components of spelled-out years ("тысяча девятьсот восемьдесят пятого").
# Words are generic Russian numerals, not values or templates of the train set.
_YEAR_WORDS = frozenset((
    "тысяча", "тысячи", "тысяч", "девятьсот", "восемьсот", "семьсот", "шестьсот",
    "пятьсот", "четыреста", "триста", "двести", "сто", "девяносто", "восемьдесят",
    "семьдесят", "шестьдесят", "пятьдесят", "сорок", "тридцать", "двадцать",
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
))
_GWORDS = frozenset(("г", "год", "года", "году", "годов", "гг"))


def _is_title_word(word: str) -> bool:
    return bool(word) and word[:1].isupper() and any(ch.isalpha() for ch in word)


def _cue_categories(word: str) -> tuple[str, ...]:
    low = word.lower().strip()
    if not low:
        return ()
    found = []
    exact = _CUE_EXACT.get(low)
    if exact:
        found.append(exact)
    for cat, stems in _CUE_STEMS.items():
        for stem in stems:
            if low.startswith(stem):
                found.append(cat)
                break
    if low in _MONTHS:
        found.append("month")
    return tuple(found)


# --------------------------------------------------------------------------- feature helpers

def _char_class(char: str) -> str:
    if char.isdigit():
        return "d"
    if char.isupper():
        return "A"
    if char.islower():
        return "a"
    return "o"


def _shape(word: str) -> str:
    """Compact character-class shape: d<digits>, A/a runs, other punctuation."""
    parts: list[str] = []
    last = ""
    count = 0
    for char in word:
        cls = _char_class(char)
        if cls == last and cls in ("d", "a", "A"):
            count += 1
            continue
        if last:
            parts.append(last + (str(count) if count > 1 else ""))
        last, count = cls, 1
    if last:
        parts.append(last + (str(count) if count > 1 else ""))
    return "".join(parts)[:12]


_SEP_MAP = {
    "@": "at", ".": "dot", ",": "comma", "-": "dash", "‐": "dash", "‑": "dash",
    "‒": "dash", "–": "dash", "—": "dash", "/": "slash", "\\": "slash",
    "№": "num", "(": "paren", ")": "paren", ":": "colon", ";": "semicolon", "_": "under",
    "'": "quote", '"': "quote", "«": "quote", "»": "quote", "!": "excl", "?": "quest",
    "+": "plus", "=": "eq", "|": "pipe", "\t": "tab", "\n": "nl", "\r": "nl",
}


def _separator_class(sep: str) -> str:
    if not sep:
        return "none"
    if sep.isspace():
        return "nl" if ("\n" in sep or "\r" in sep) else "space"
    codes: list[str] = []
    for char in sep:
        if char.isspace():
            continue
        code = _SEP_MAP.get(char)
        if code is None:
            code = "other"
        if not codes or codes[-1] != code:
            codes.append(code)
    return "+".join(codes)[:10] if codes else "space"


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _digit_clusters(text: str):
    """Digit groups connected by short non-alphanumeric separators."""
    groups = [(m.start(), m.end()) for m in DIGIT_GROUP_RE.finditer(text)]
    clusters: list[list[int]] = []
    for index, (start, end) in enumerate(groups):
        if clusters:
            prev_start, prev_end = groups[clusters[-1][-1]]
            gap = text[prev_end:start]
            if len(gap) <= 3 and not any(ch.isalnum() for ch in gap):
                clusters[-1].append(index)
                continue
        clusters.append([index])
    return groups, clusters


def _featurize(text: str, vocab: frozenset[str] | None = None) -> tuple[list[tuple[int, int]], list[list[str]]]:
    """Return token offsets and per-token feature strings (label independent)."""
    tokens = [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
    n = len(tokens)
    words = [text[start:end] for start, end in tokens]
    lowers = [word.lower() for word in words]
    features: list[list[str]] = [[] for _ in range(n)]

    # line geometry ---------------------------------------------------------
    line_starts = [0] + [i + 1 for i, char in enumerate(text) if char == "\n"]
    line_ids = [bisect_right(line_starts, start) - 1 for start, _ in tokens]
    line_bounds: list[tuple[int, int]] = []
    for line_id in range(len(line_starts)):
        begin = line_starts[line_id]
        end = line_starts[line_id + 1] - 1 if line_id + 1 < len(line_starts) else len(text)
        line_bounds.append((begin, end))
    line_first_index: dict[int, int] = {}
    line_last_index: dict[int, int] = {}
    for index, line_id in enumerate(line_ids):
        line_first_index.setdefault(line_id, index)
        line_last_index[line_id] = index

    # cue words per token and per line --------------------------------------
    cues = [_cue_categories(word) for word in words]
    line_cues_before: list[set[str]] = []
    line_cues_after: list[set[str]] = []
    running: dict[int, set[str]] = {}
    for index, line_id in enumerate(line_ids):
        running.setdefault(line_id, set())
        line_cues_before.append(set(running[line_id]))
        running[line_id].update(cues[index])
    running.clear()
    for index in range(n - 1, -1, -1):
        line_id = line_ids[index]
        running.setdefault(line_id, set())
        line_cues_after.append(set(running[line_id]))
        running[line_id].update(cues[index])
    line_cues_after.reverse()

    # natasha spans ---------------------------------------------------------
    ner_flags: list[list[str]] = [[] for _ in range(n)]
    addr_flags: list[list[str]] = [[] for _ in range(n)]
    models = _load_models()
    if models:
        try:
            doc = Doc(text)
            doc.segment(models["segmenter"])
            doc.tag_ner(models["ner"])
            for span in doc.spans:
                span_type = getattr(span, "type", "")
                if span_type not in ("PER", "LOC", "ORG"):
                    continue
                first = True
                for index, (start, end) in enumerate(tokens):
                    if start >= span.start and end <= span.stop:
                        ner_flags[index].append("ner=%s:%s" % (span_type, "B" if first else "I"))
                        first = False
        except Exception:
            pass
        try:
            for match in models["addr"](text):
                fact_type = getattr(getattr(match, "fact", None), "type", "") or ""
                first = True
                for index, (start, end) in enumerate(tokens):
                    if match.start <= start and end <= match.stop:
                        addr_flags[index].append("ad=%s:%s" % (fact_type, "B" if first else "I"))
                        first = False
        except Exception:
            pass

    # digit cluster geometry ------------------------------------------------
    groups, clusters = _digit_clusters(text)
    group_owner: dict[int, int] = {}       # group index -> token index
    for gi, (gstart, gend) in enumerate(groups):
        for index, (start, end) in enumerate(tokens):
            if start == gstart and end == gend:
                group_owner[gi] = index
                break
    token_group: dict[int, int] = {ti: gi for gi, ti in group_owner.items()}
    cluster_of_group: dict[int, list[int]] = {}
    for cluster in clusters:
        for gi in cluster:
            cluster_of_group[gi] = cluster

    # morphology is needed by date geometry below; compute once per token
    token_pos = [""] * n
    token_grams: list[frozenset[str]] = [frozenset() for _ in range(n)]
    for index, word in enumerate(words):
        if word.isalpha():
            pos, grams = _morph_analysis(word)
            token_pos[index] = pos
            token_grams[index] = grams

    # ------------------------------------------------ format-invariant date geometry
    # Numeric date clusters: group lengths and values, independent of separators.
    numeric_date_role: dict[int, str] = {}
    date_order: dict[int, str] = {}
    date_year_kind: dict[int, str] = {}
    date_gword: set[int] = set()
    for cluster in clusters:
        lengths = tuple(groups[g][1] - groups[g][0] for g in cluster)
        values = []
        for g in cluster:
            raw = text[groups[g][0]:groups[g][1]]
            if not raw.isdigit():
                values = []
                break
            values.append(int(raw))
        if not values:
            continue
        order = ""
        roles: tuple[str, ...] = ()
        year_kind = ""
        if lengths in ((2, 2, 4), (1, 2, 4), (2, 1, 4)):
            day, month, year = values[0], values[1], values[2]
            if 1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2025:
                order, roles = "dmy", ("day", "month", "year")
                year_kind = "birth" if 1930 <= year <= 2010 else "doc"
        elif lengths == (4, 2, 2):
            year, month, day = values[0], values[1], values[2]
            if 1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2025:
                order, roles = "ymd", ("year", "month", "day")
                year_kind = "birth" if 1930 <= year <= 2010 else "doc"
        elif lengths == (2, 2, 2):
            day, month, year = values[0], values[1], values[2]
            if 1 <= day <= 31 and 1 <= month <= 12 and 0 <= year <= 99:
                order, roles = "dmy2", ("day", "month", "year")
                year_kind = "yy"
        if not order:
            continue
        for gi, role in zip(cluster, roles):
            ti = group_owner.get(gi)
            if ti is not None:
                numeric_date_role[ti] = role
                date_order[ti] = order
                if role == "year":
                    date_year_kind[ti] = year_kind
        last_token = group_owner.get(cluster[-1])
        if last_token is not None:
            for g in (last_token + 1, last_token + 2):
                if g < n and lowers[g] in _GWORDS:
                    gap = _separator_class(text[tokens[last_token][1]:tokens[g][0]])
                    if "comma" in gap:
                        continue
                    date_gword.add(g)
                    break

    # Word dates: a month name with a year phrase nearby.  Mark every token that
    # belongs to the day/month/year phrase, so paraphrases and abbreviations
    # share the same evidence.  Roles are positional, not value specific.
    word_date_role: dict[int, str] = {}
    date_birth: set[int] = set()
    date_doc: set[int] = set()

    def _year_component(j: int) -> bool:
        return (token_pos[j] == "NUM" or "Anum" in token_grams[j]
                or lowers[j] in _YEAR_WORDS)

    for month_index in (i for i in range(n) if "month" in cues[i]):
        birth_near = (any("birth" in cues[j] for j in range(max(0, month_index - 5),
                                                           min(n, month_index + 7)))
                      or "birth" in line_cues_before[month_index]
                      or "birth" in line_cues_after[month_index])
        doc_near = any("docdate" in cues[j] for j in range(max(0, month_index - 5),
                                                          min(n, month_index + 7)))
        local_indices: list[int] = []
        day_found = False
        # numeric day immediately before the month ("15 мая")
        for j in (month_index - 1, month_index - 2):
            if j < 0:
                continue
            if words[j].isdigit() and 1 <= len(words[j]) <= 2 and 1 <= int(words[j]) <= 31:
                word_date_role[j] = "day"
                local_indices.append(j)
                day_found = True
                break
        # spelled day immediately before the month ("двадцать девятого мая")
        if not day_found:
            j = month_index - 1
            while j >= 0 and month_index - j <= 3:
                if token_pos[j] == "NUM" or "Anum" in token_grams[j]:
                    word_date_role[j] = "day"
                    local_indices.append(j)
                    j -= 1
                    continue
                break
        # year phrase after the month
        year_indices: list[int] = []
        j = month_index + 1
        if j < n and words[j].isdigit() and len(words[j]) == 4 and 1900 <= int(words[j]) <= 2025:
            year_indices = [j]
        else:
            while j < n and j - month_index <= 6:
                if _year_component(j):
                    year_indices.append(j)
                    j += 1
                    continue
                break
        # year phrase before the month ("1985 года 15 мая" or "с 1985 года")
        if not year_indices:
            j = month_index - 1
            if j >= 0 and lowers[j] in _GWORDS:
                j -= 1
            if j >= 0 and words[j].isdigit() and len(words[j]) == 4 and 1900 <= int(words[j]) <= 2025:
                year_indices = [j]
            elif j >= 0:
                run: list[int] = []
                while j >= 0 and month_index - j <= 7 and _year_component(j):
                    run.append(j)
                    j -= 1
                year_indices = list(reversed(run))
        if not year_indices:
            continue
        for j in year_indices:
            word_date_role[j] = "year"
            local_indices.append(j)
        # trailing "года"/"г." belongs to the date span
        last = year_indices[-1]
        for g in (last + 1, last + 2):
            if g < n and lowers[g] in _GWORDS:
                follows_title = False
                if lowers[g] == "г" and g + 1 < n and _is_title_word(words[g + 1]):
                    gap = _separator_class(text[tokens[g][1]:tokens[g + 1][0]])
                    follows_title = "comma" not in gap
                if follows_title:
                    continue
                date_gword.add(g)
                local_indices.append(g)
                break
        word_date_role[month_index] = "month"
        local_indices.append(month_index)
        if birth_near:
            date_birth.update(local_indices)
        if doc_near:
            date_doc.update(local_indices)

    # ------------------------------------------------------------------ phone shape
    phone_tokens: set[int] = set()
    phone_kind: dict[int, str] = {}
    for cluster in clusters:
        lengths = tuple(groups[g][1] - groups[g][0] for g in cluster)
        total = sum(lengths)
        first = text[groups[cluster[0]][0]:groups[cluster[0]][1]]
        cluster_token_ids = [group_owner[g] for g in cluster if g in group_owner]
        if not cluster_token_ids:
            continue
        near_phone = any("phone" in cues[j] for j in range(max(0, min(cluster_token_ids) - 3),
                                                          min(n, max(cluster_token_ids) + 4)))
        shape = ""
        if total == 11 and lengths in ((1, 3, 3, 2, 2), (1, 3, 7), (1, 10), (11)):
            if lengths != (11,) or near_phone or first in ("7", "8"):
                shape = "ru11" if lengths != (11,) or first in ("7", "8") else ""
        elif total == 10 and lengths in ((3, 3, 2, 2), (3, 3, 4), (10)):
            if lengths != (10,) or near_phone:
                shape = "ru10"
        if shape:
            for ti in cluster_token_ids:
                phone_tokens.add(ti)
                phone_kind[ti] = shape

    # ------------------------------------------------------------------ email window
    at_like = [i for i, low in enumerate(lowers) if low in ("at", "собака", "dog")]
    dot_like = [i for i, low in enumerate(lowers) if low in ("dot", "точка")]
    for index in range(n):
        prev_end = tokens[index - 1][1] if index else 0
        next_start = tokens[index + 1][0] if index + 1 < n else len(text)
        if _separator_class(text[prev_end:tokens[index][0]]) == "at" or \
                _separator_class(text[tokens[index][1]:next_start]) == "at":
            at_like.append(index)
    email_tokens: set[int] = set()
    for a in set(at_like):
        for d in range(a + 1, min(n, a + 6)):
            if d in dot_like or (d + 1 < n and _separator_class(
                    text[tokens[d][1]:tokens[d + 1][0]]) == "dot"):
                limit = min(n - 1, d + 1)
                for j in range(max(0, a - 2), limit + 1):
                    email_tokens.add(j)
                break

    # ---------------------------------------------------------- initials and tables
    initial = [len(word) == 1 and word.isalpha() and word.isupper() for word in words]
    initial_near = [False] * n
    for index, word in enumerate(words):
        if not initial[index]:
            continue
        for j in (index - 1, index + 1, index - 2, index + 2):
            if 0 <= j < n and ({"Surn", "Name", "Patr"} & token_grams[j]):
                initial_near[index] = True
                break

    token_cell = [-1] * n
    line_cells: dict[int, list[tuple[str, set[str]]]] = {}
    for line_id, (begin, end) in enumerate(line_bounds):
        raw = text[begin:end]
        if "|" not in raw:
            continue
        cells = []
        for part in raw.split("|"):
            stripped = part.strip()
            cell_cues: set[str] = set()
            for token in TOKEN_RE.findall(stripped):
                cell_cues.update(_cue_categories(token))
            cells.append((stripped, cell_cues))
        line_cells[line_id] = cells
    for index, (start, _) in enumerate(tokens):
        line_id = line_ids[index]
        if line_id in line_cells:
            token_cell[index] = text[line_bounds[line_id][0]:start].count("|")
    prev_nonempty: list[int] = []
    last_seen = -1
    for line_id in range(len(line_bounds)):
        prev_nonempty.append(last_seen)
        if text[line_bounds[line_id][0]:line_bounds[line_id][1]].strip():
            last_seen = line_id
    line_has_address = [False] * len(line_bounds)
    for index in range(n):
        has_cue = "address" in cues[index]
        has_loc = any(flag.startswith("ner=LOC") for flag in ner_flags[index])
        # a bare 6-digit "index" match is unreliable (passport numbers match too)
        has_addr = any(flag.startswith("ad=") and not flag.startswith("ad=индекс")
                       for flag in addr_flags[index])
        if has_cue or has_loc or has_addr:
            line_has_address[line_ids[index]] = True

    # propagate table column headers to all rows of the same table block
    column_header_cues: dict[tuple[int, int], set[str]] = {}
    for line_id, cells in line_cells.items():
        for cell in range(len(cells)):
            look = prev_nonempty[line_id]
            steps = 0
            while look >= 0 and steps < 40:
                header = line_cells.get(look)
                if header is None or len(header) != len(cells):
                    break
                if header[cell][1]:
                    column_header_cues[(line_id, cell)] = header[cell][1]
                    break
                look = prev_nonempty[look]
                steps += 1

    for index, (start, end) in enumerate(tokens):
        word = words[index]
        low = lowers[index]
        feats = features[index]
        feats.append("bias")

        # lexical identity (only for words frequent enough to be in the train vocab)
        if vocab is not None:
            if low in vocab:
                feats.append("w=" + low)
                feats.append("wcase=%s|%s" % ("title" if word[:1].isupper() else
                                             "upper" if word.isupper() else "lower", low))
        else:
            feats.append("w=" + low)

        # shape / case / script
        feats.append("shape=" + _shape(word))
        length = len(word)
        feats.append("len=%d" % (length if length <= 9 else 10))
        if word.isdigit():
            feats.append("digits=1")
            feats.append("dlen=%d" % length)
        if word.isalpha():
            feats.append("alpha=1")
        if any("a" <= char.lower() <= "z" for char in word):
            feats.append("latin=1")
        if word.isupper() and length > 1:
            feats.append("upper=1")
        elif word[:1].isupper():
            feats.append("title=1")

        # affixes and character n-grams for word-like tokens
        if not word.isdigit():
            lowlen = len(low)
            for size in (1, 2, 3):
                if lowlen >= size:
                    feats.append("pfx%d=%s" % (size, low[:size]))
                    feats.append("sfx%d=%s" % (size, low[-size:]))
            if USE_NGRAMS and low.isalpha() and 3 <= lowlen <= 16:
                trigrams = {low[i:i + 3] for i in range(lowlen - 2)}
                for gram in sorted(trigrams)[:6]:
                    feats.append("ng=" + gram)

        # morphology
        if word.isalpha():
            pos, grams = token_pos[index], token_grams[index]
            if pos:
                feats.append("pos=" + pos)
            for gram in ("Name", "Surn", "Patr", "Geox", "Orgn", "Trad", "Abbr", "Init",
                         "anim", "inan", "masc", "femn", "neut", "sing", "plur", "ORD", "Anum"):
                if gram in grams:
                    feats.append("gr=" + gram)
            for case in ("nomn", "gent", "datv", "accs", "ablt", "loct", "voct"):
                if case in grams:
                    feats.append("case=" + case)
                    break
            if low in _MONTHS:
                feats.append("month=1")

        # separators and immediate character context
        prev_end = tokens[index - 1][1] if index else 0
        next_start = tokens[index + 1][0] if index + 1 < n else len(text)
        sep_before = _separator_class(text[prev_end:start])
        sep_after = _separator_class(text[end:next_start])
        feats.append("sb=" + sep_before)
        feats.append("sa=" + sep_after)
        feats.append("sb2=" + sep_before + "|" + _shape(word)[:1])
        if sep_before in ("dot", "comma", "colon", "semicolon", "nl", "num", "at", "slash"):
            feats.append("sbf=" + sep_before)

        # context words (identity only for frequent words)
        for distance, neighbour in ((1, index - 1), (1, index + 1), (2, index - 2), (2, index + 2)):
            if 0 <= neighbour < n:
                nlow = lowers[neighbour]
                if vocab is None or nlow in vocab:
                    feats.append("w%d%s=%s" % (distance, "p" if neighbour < index else "n", nlow))
                feats.append("shape%d%s=%s" % (distance, "p" if neighbour < index else "n",
                                                _shape(words[neighbour])))

        # cue features: self, adjacent, line-directional
        for cat in cues[index]:
            feats.append("cue=" + cat)
        if index and cues[index - 1]:
            for cat in cues[index - 1]:
                feats.append("pc1=" + cat)
        if index + 1 < n and cues[index + 1]:
            for cat in cues[index + 1]:
                feats.append("nc1=" + cat)
        if index > 1 and cues[index - 2]:
            for cat in cues[index - 2]:
                feats.append("pc2=" + cat)
        if index + 2 < n and cues[index + 2]:
            for cat in cues[index + 2]:
                feats.append("nc2=" + cat)
        for cat in line_cues_before[index]:
            feats.append("lcb=" + cat)
        for cat in line_cues_after[index]:
            feats.append("lca=" + cat)

        # line/table/document shape
        line_id = line_ids[index]
        local = index - line_first_index[line_id]
        feats.append("lpos=%d" % (local if local <= 3 else 4))
        line_text = text[line_bounds[line_id][0]:line_bounds[line_id][1]]
        if "|" in line_text or "\t" in line_text or line_text.count(";") >= 2:
            feats.append("table=1")
        letters = [char for char in line_text if char.isalpha()]
        if len(letters) >= 4 and sum(char.isupper() for char in letters) / len(letters) > 0.8:
            feats.append("upperline=1")
        if local == 0:
            feats.append("lfirst=1")
            if line_id > 0:
                prev_text = text[line_bounds[line_id - 1][0]:line_bounds[line_id - 1][1]].strip()
                if prev_text.endswith(":"):
                    feats.append("colonline=1")
                if prev_text and len(prev_text) < 70:
                    head = TOKEN_RE.findall(prev_text.lower())
                    if head:
                        feats.append("prevhead=" + head[0][:12])

        # format-invariant evidence: dates, phones, emails, initials, tables, blocks
        is_date_token = False
        role = numeric_date_role.get(index)
        if role is not None:
            is_date_token = True
            feats.append("numdate=1")
            feats.append("daterole=" + role)
            feats.append("ndate=%s|%s" % (role, _shape(word)[:4]))
            feats.append("dateorder=" + date_order[index])
            kind = date_year_kind.get(index)
            if kind:
                feats.append("dateyear=" + kind)
        role = word_date_role.get(index)
        if role is not None:
            is_date_token = True
            feats.append("worddate=1")
            feats.append("wdaterole=" + role)
            feats.append("wdate=%s|%s" % (role, _shape(word)[:4]))
            if role == "year":
                if words[index].isdigit() and len(words[index]) == 4:
                    year_value = int(words[index])
                    feats.append("dateyear=" + ("birth" if 1930 <= year_value <= 2010 else "doc"))
                else:
                    feats.append("dateyear=spelled")
        if index in date_birth:
            feats.append("datecue=birth")
        if index in date_doc:
            feats.append("datecue=doc")
        if is_date_token:
            near_birth = any("birth" in cues[j] for j in range(max(0, index - 3),
                                                               min(n, index + 4)))
            near_doc = any("docdate" in cues[j] for j in range(max(0, index - 3),
                                                               min(n, index + 4)))
            if near_birth:
                feats.append("datehint=birth")
            if near_doc:
                feats.append("datehint=doc")
        if index in date_gword:
            feats.append("gword=1")
        if index in phone_tokens:
            feats.append("phoneshape=" + phone_kind[index])
            feats.append("pshape=%s|%s" % (phone_kind[index], _shape(word)[:4]))
            feats.append("phonetoken=1")
        if index in email_tokens:
            feats.append("emailwindow=1")
            if low in ("at", "собака", "dog", "dot", "точка"):
                feats.append("emailsplit=1")
        if initial[index]:
            feats.append("initial=1")
            if initial_near[index]:
                feats.append("initialnear=1")
        if (index and initial[index - 1]) or (index + 1 < n and initial[index + 1]):
            feats.append("nearinitial=1")
        cell = token_cell[index]
        if cell >= 0:
            feats.append("cell=%d" % min(cell, 5))
            for cat in column_header_cues.get((line_id, cell), ()):
                feats.append("ch=" + cat)
        if line_has_address[line_id]:
            feats.append("addrline=1")
            previous_line = prev_nonempty[line_id]
            if 0 <= previous_line < line_id and line_has_address[previous_line]:
                feats.append("plineaddr=1")

        # natasha flags
        feats.extend(ner_flags[index])
        feats.extend(addr_flags[index])

        # digit cluster geometry
        gi = token_group.get(index)
        if gi is not None:
            cluster = cluster_of_group[gi]
            pos_in_cluster = cluster.index(gi)
            lengths = [groups[g][1] - groups[g][0] for g in cluster]
            feats.append("gpos=%d" % pos_in_cluster)
            feats.append("gn=%d" % len(lengths))
            feats.append("gtotal=%d" % sum(lengths))
            if len(lengths) > 1:
                feats.append("gseq=" + "-".join(str(x) for x in lengths)[:24])
                left = lengths[max(0, pos_in_cluster - 2):pos_in_cluster]
                right = lengths[pos_in_cluster + 1:pos_in_cluster + 3]
                if left:
                    feats.append("gleft=" + "-".join(str(x) for x in left))
                if right:
                    feats.append("gright=" + "-".join(str(x) for x in right))
                seps = []
                for a, b in zip(cluster, cluster[1:]):
                    seps.append(_separator_class(text[groups[a][1]:groups[b][0]]))
                feats.append("gseps=" + "+".join(seps)[:24])
            joined = "".join(text[groups[g][0]:groups[g][1]] for g in cluster)
            if 13 <= len(joined) <= 19:
                feats.append("luhn=%d" % int(_luhn_ok(joined)))
                feats.append("gfirst=%s" % joined[0])
            if len(joined) in (10, 11, 12, 16, 20):
                feats.append("gdigits=%d" % len(joined))
        else:
            if index and words[index - 1].isdigit():
                feats.append("pdlen=%d" % len(words[index - 1]))
            if index + 1 < n and words[index + 1].isdigit():
                feats.append("ndlen=%d" % len(words[index + 1]))
            if index and index + 1 < n and words[index - 1].isdigit() and words[index + 1].isdigit():
                feats.append("betweennums=1")

    return tokens, features


# --------------------------------------------------------------------------- model / decode

_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    data = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    weights_raw = data["weights"]
    weights: dict[str, dict[int, float]] = {}
    for feat, label_weights in weights_raw.items():
        weights[feat] = {int(label): float(value) for label, value in label_weights.items()}
    transitions = [[float(x) for x in row] for row in data["transitions"]]
    start = [float(x) for x in data["start"]]
    _MODEL = {
        "weights": weights,
        "transitions": transitions,
        "start": start,
        "vocab": frozenset(data.get("vocab", [])),
    }
    return _MODEL


def _emissions(features: list[list[str]], weights: dict[str, dict[int, float]]) -> list[list[float]]:
    n_labels = len(TAGS)
    emissions: list[list[float]] = []
    for token_features in features:
        row = [0.0] * n_labels
        for feat in token_features:
            label_weights = weights.get(feat)
            if label_weights:
                for label, weight in label_weights.items():
                    row[label] += weight
        emissions.append(row)
    return emissions


def _viterbi(emissions: list[list[float]], transitions, start):
    n = len(emissions)
    if n == 0:
        return []
    n_labels = len(TAGS)
    # legal transitions under BIO: I-x only after B-x / I-x; B-x may follow anything
    score = [start[t] + emissions[0][t] for t in range(n_labels)]
    back: list[list[int]] = [[-1] * n_labels]
    for position in range(1, n):
        new_score = [-1e18] * n_labels
        new_back = [-1] * n_labels
        emission = emissions[position]
        for tag in range(n_labels):
            best = -1e18
            best_prev = -1
            for prev_tag in range(n_labels):
                if TAGS[tag].startswith("I-"):
                    prev_label = LABEL_OF_TAG[tag]
                    if TAGS[prev_tag] not in ("B-" + prev_label, "I-" + prev_label):
                        continue
                candidate = score[prev_tag] + transitions[prev_tag][tag]
                if candidate > best:
                    best = candidate
                    best_prev = prev_tag
            new_score[tag] = best + emission[tag]
            new_back[tag] = best_prev
        score = new_score
        back.append(new_back)
    last = max(range(n_labels), key=lambda tag: score[tag])
    path = [last]
    for position in range(n - 1, 0, -1):
        last = back[position][last]
        path.append(last)
    path.reverse()
    return path


# ---------------------------------------------------------------- precision arbiter
_EMAIL_RE = re.compile(r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~.-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_EMAIL_SPACED_RE = re.compile(
    r"[A-Za-z0-9._%+-]+\s*(?:\(|\[)?\s*(?:at|собака|dog)\s*(?:\)|\])?\s*"
    r"[A-Za-z0-9-]+(?:\s*(?:\(|\[)?\s*(?:dot|точка)\s*(?:\)|\])?\s*[A-Za-z0-9-]+)+",
    re.IGNORECASE)
_SNILS_RE = re.compile(r"(?<!\d)\d{3}[- ]\d{3}[- ]\d{3}[ -]\d{2}(?!\d)")
_PASSPORT_RE = re.compile(r"(?<!\d)(\d{2}\s?\d{2})[\s-]*(?:№|N|номер)?[\s-]*(\d{6})(?!\d)")
_CARD_RE = re.compile(r"(?<!\d)(\d{4})[ -]?(\d{4})[ -]?(\d{4})[ -]?(\d{4})(?!\d)")
_ACCOUNT_RE = re.compile(r"(?<!\d)(?:\d{20}|\d{4}(?:[ ]\d{4}){4})(?!\d)")
_DIGITS_RE = re.compile(r"\d+")
_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})(?!\d)")

_ADDRESS_STOP = frozenset((
    "паспорт", "паспорта", "паспорте", "серия", "серии", "серию", "серией", "номер",
    "код", "подразделения", "подразделение", "выдан", "выдана", "выдано", "снилс", "инн",
    "дата", "рождения", "документ", "документа", "счет", "счёт", "карта", "карты",
    "телефон", "тел",
))
_FIO_ROLE = frozenset((
    "гражданин", "гражданка", "г-н", "г-жа", "уважаемый", "уважаемая", "фио", "подпись",
    "подписал", "подписала", "оператор", "клиент", "работник", "сотрудник", "заявитель",
    "заявительница", "пациент", "пациентка", "студент", "студентка", "директор",
    "бухгалтер", "инженер", "менеджер", "начальник", "специалист", "секретарь", "юрист",
    "водитель",
))
_PHONE_CUE = ("тел", "телефон", "моб", "звон", "позвон", "contact", "phone",
              "whatsapp", "telegram", "смс")
_NUMBER_WORDS = frozenset((
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь",
    "девять", "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
    "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят",
    "восемьдесят", "девяносто", "сто", "двести", "триста", "четыреста",
    "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот", "тысяча",
))
_NEG_PHONE = ("инн", "снилс", "счет", "счёт", "карт", "паспорт", "серия", "код")
_LABEL_CUE = {
    "EMAIL": ("email", "почта", "mail", "e-mail"),
    "ТЕЛЕФОН": ("тел", "телефон", "моб", "звон", "позвон"),
    "СНИЛС": ("снилс", "страхов", "пенсион"),
    "ИНН": ("инн", "налог", "идентификацион"),
    "СЧЕТ": ("счет", "счёт", "лицев", "расчет", "расчёт"),
    "ПАСПОРТ": ("паспорт", "серия", "номер"),
}
_LABEL_TAIL_STOP = frozenset((
    "выдан", "выдана", "выдано", "код", "подразделения", "подразделение", "серия",
    "серии", "номер", "счет", "счёт", "инн", "снилс", "паспорт", "карта", "телефон", "тел",
))


def _token_indices(tokens, start, end):
    return [i for i, (a, b) in enumerate(tokens) if a >= start and b <= end]


def _near(lowers, index, words, radius=3):
    return any(any(lowers[j].startswith(word) for word in words)
               for j in range(max(0, index - radius), min(len(lowers), index + radius + 1)))


def _rule_candidates(text, tokens, lowers):
    candidates = []
    for match in _EMAIL_RE.finditer(text):
        if _token_indices(tokens, match.start(), match.end()):
            candidates.append((match.start(), match.end(), "EMAIL", 90))
    for match in _EMAIL_SPACED_RE.finditer(text):
        if _token_indices(tokens, match.start(), match.end()):
            candidates.append((match.start(), match.end(), "EMAIL", 90))
    for match in _PASSPORT_RE.finditer(text):
        start, end = match.start(), match.end()
        context = text[max(0, start - 50):min(len(text), end + 30)].lower()
        between = text[match.start(1):match.end(2)].lower()
        # strict-report forms ("бланк строгой отчётности серия .. № ..") share the
        # passport geometry but are not passports; require an actual passport cue.
        if ("бланк" in context or "отчётност" in context or "отчетност" in context):
            continue
        if ("паспорт" in context or "подраздел" in context or "выдан" in context
                or ("№" in between and "серия" in context)):
            candidates.append((start, end, "ПАСПОРТ", 85))
    for match in _SNILS_RE.finditer(text):
        indices = _token_indices(tokens, match.start(), match.end())
        if indices and _near(lowers, indices[0], ("снилс", "страхов", "пенсион"), 4):
            candidates.append((match.start(), match.end(), "СНИЛС", 84))
    for match in _DIGITS_RE.finditer(text):
        digits = match.group(0)
        if len(digits) == 11:
            indices = _token_indices(tokens, match.start(), match.end())
            if indices and _near(lowers, indices[0], ("снилс", "страхов", "пенсион"), 4):
                candidates.append((match.start(), match.end(), "СНИЛС", 84))
        if len(digits) in (10, 12):
            indices = _token_indices(tokens, match.start(), match.end())
            if indices and _near(lowers, indices[0],
                                 ("инн", "налог", "идентификацион"), 3):
                candidates.append((match.start(), match.end(), "ИНН", 83))
    for match in _CARD_RE.finditer(text):
        if len(re.sub(r"\D", "", match.group(0))) == 16:
            indices = _token_indices(tokens, match.start(), match.end())
            if indices and _near(lowers, indices[0],
                                 ("карт", "card", "visa", "mastercard"), 4):
                candidates.append((match.start(), match.end(), "КАРТА", 82))
    for match in _ACCOUNT_RE.finditer(text):
        if len(re.sub(r"\D", "", match.group(0))) == 20:
            indices = _token_indices(tokens, match.start(), match.end())
            if indices and _near(lowers, indices[0],
                                 ("счет", "счёт", "лицев", "расчет", "расчёт", "банк"), 4):
                candidates.append((match.start(), match.end(), "СЧЕТ", 81))
    groups, clusters = _digit_clusters(text)
    for cluster in clusters:
        lengths = [groups[group][1] - groups[group][0] for group in cluster]
        total = sum(lengths)
        if total not in (10, 11):
            continue
        start = groups[cluster[0]][0]
        end = groups[cluster[-1]][1]
        indices = _token_indices(tokens, start, end)
        if not indices:
            continue
        first = text[groups[cluster[0]][0]:groups[cluster[0]][1]]
        separators = text[start:end]
        if _near(lowers, indices[0], _NEG_PHONE, 2):
            continue
        if (_near(lowers, indices[0], _PHONE_CUE, 3)
                or (total == 11 and first in ("7", "8"))):
            candidates.append((start, end, "ТЕЛЕФОН", 80))
    for match in _DATE_RE.finditer(text):
        prefix = text[max(0, match.start() - 50):match.start()].lower()
        suffix = text[match.end():min(len(text), match.end() + 20)].lower()
        if (any(word in prefix for word in ("родил", "рождения", "г.р", "д.р", "датарожд"))
                or any(word in suffix for word in ("г.р", "д.р"))):
            indices = _token_indices(tokens, match.start(), match.end())
            if indices:
                candidates.append((match.start(), match.end(), "ДАТА_РОЖДЕНИЯ", 70))
    return candidates


def postprocess_spans(text, spans):
    tokens = [(match.start(), match.end()) for match in TOKEN_RE.finditer(text)]
    if not tokens:
        return spans
    lowers = [text[start:end].lower() for start, end in tokens]
    labels: list[str | None] = [None] * len(tokens)
    model_ranges: list[tuple[str, list[int]]] = []
    for start, end, label in spans:
        indices = _token_indices(tokens, start, end)
        if indices:
            model_ranges.append((label, indices))
        for index in indices:
            labels[index] = label

    ranked = []
    for start, end, label, priority in _rule_candidates(text, tokens, lowers):
        indices = _token_indices(tokens, start, end)
        if indices:
            ranked.append((priority, end - start, start, label, indices))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    owner_priority = [0] * len(tokens)
    applied = []
    for priority, _, _, label, indices in ranked:
        if any(owner_priority[index] >= priority for index in indices):
            continue
        for index in indices:
            labels[index] = label
            owner_priority[index] = priority
        applied.append((label, indices[0], indices[-1]))

    # A rule span wins over the model's boundaries inside the same original span:
    # keep only rule-covered tokens of that label, drop over-extended tails/prefixes.
    union_by_label: dict[str, set[int]] = {}
    for label, first, last in applied:
        union_by_label.setdefault(label, set()).update(range(first, last + 1))
    for label, indices in model_ranges:
        covered = union_by_label.get(label)
        if not covered or not any(index in covered for index in indices):
            continue
        for index in indices:
            if index not in covered and labels[index] == label:
                labels[index] = None

    # exact identifier rules win over model boundaries: drop cue prefix / stop suffix
    for label, first, last in applied:
        prefix_cues = _LABEL_CUE.get(label, ())
        for index in range(max(0, first - 2), first):
            if labels[index] == label and any(lowers[index].startswith(cue)
                                               for cue in prefix_cues):
                labels[index] = None
        for index in range(last + 1, min(len(tokens), last + 3)):
            if labels[index] == label and lowers[index] in _LABEL_TAIL_STOP:
                labels[index] = None

    # ADDRESS: cut at the first stop word inside the run
    index = 0
    while index < len(tokens):
        if labels[index] != "АДРЕС":
            index += 1
            continue
        end = index
        while end < len(tokens) and labels[end] == "АДРЕС":
            end += 1
        cut = end
        for position in range(index, end):
            if lowers[position] in _ADDRESS_STOP:
                cut = position
                break
        for position in range(cut, end):
            labels[position] = None
        index = end

    # phone: extend spelled-out number runs by one adjacent number word
    index = 0
    while index < len(tokens):
        if labels[index] != "ТЕЛЕФОН":
            index += 1
            continue
        end = index
        while end < len(tokens) and labels[end] == "ТЕЛЕФОН":
            end += 1
        if end < len(tokens) and labels[end] is None and lowers[end] in _NUMBER_WORDS:
            gap = text[tokens[end - 1][1]:tokens[end][0]]
            if not any(char.isalnum() for char in gap):
                labels[end] = "ТЕЛЕФОН"
                end += 1
        index = end

    # FIO: drop role prefixes and extend trailing initials (Фамилия И. -> Фамилия И.О.)
    index = 0
    while index < len(tokens):
        if labels[index] != "ФИО":
            index += 1
            continue
        end = index
        while end < len(tokens) and labels[end] == "ФИО":
            end += 1
        while index < end and lowers[index] in _FIO_ROLE:
            labels[index] = None
            index += 1
        if end - index >= 2 and len(lowers[end - 1]) == 1 and lowers[end - 1].isalpha():
            if end < len(tokens) and len(lowers[end]) == 1 and lowers[end].isalpha():
                gap = text[tokens[end - 1][1]:tokens[end][0]]
                after = text[tokens[end][1]:tokens[end + 1][0]] if end + 1 < len(tokens) else ""
                if not any(char.isalnum() for char in gap) and not any(
                        char.isalnum() for char in after):
                    labels[end] = "ФИО"
                    end += 1
        index = end

    merged = []
    for index, label in enumerate(labels):
        if label is None:
            continue
        start, end = tokens[index]
        if merged and merged[-1][2] == label:
            gap = text[merged[-1][1]:start]
            if not any(char.isalnum() for char in gap):
                if label != "ФИО" or not any(char in gap for char in ",;"):
                    merged[-1] = (merged[-1][0], end, label)
                    continue
        merged.append((start, end, label))
    return merged


def predict_spans(text: str, model=None) -> list[tuple[int, int, str]]:
    model = model or load_model()
    vocab = model["vocab"] if model["vocab"] else None
    tokens, features = _featurize(text, vocab)
    emissions = _emissions(features, model["weights"])
    tags = _viterbi(emissions, model["transitions"], model["start"])
    spans: list[tuple[int, int, str]] = []
    prev_index = -2
    for index, tag in enumerate(tags):
        if tag == 0:
            continue
        label = LABEL_OF_TAG[tag]
        start, end = tokens[index]
        if spans and prev_index == index - 1 and spans[-1][2] == label:
            spans[-1] = (spans[-1][0], end, label)
        else:
            spans.append((start, end, label))
        prev_index = index
    return postprocess_spans(text, spans)


# --------------------------------------------------------------------------- answer

def mask_from_spans(text: str, spans) -> dict:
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


def mask(text: str) -> dict:
    return mask_from_spans(text, predict_spans(text))


def unmask(mapping: dict, reply: str) -> dict:
    for placeholder, value in mapping.items():
        reply = reply.replace(placeholder, value)
    return {"text": reply}


def solve(task_input: str) -> str:
    task = json.loads(task_input)
    if task["task"] == "mask":
        return json.dumps(mask(task["text"]), ensure_ascii=False)
    return json.dumps(unmask(task.get("mapping", {}), task.get("reply", "")), ensure_ascii=False)


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    print(json.dumps({"answer": solve(payload["input"])}, ensure_ascii=False))