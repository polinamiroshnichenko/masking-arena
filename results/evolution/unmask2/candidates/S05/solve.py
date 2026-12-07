"""case-inflect2: восстановление ПДн по mapping с падежным склонением ФИО.

Механизм:
1) Искажённые метки (регистр, без скобок, `_`/`-`/пробел, markdown-звёзды,
   приписанное окончание-хвост) распознаются по классу и номеру из mapping.
2) Не-ФИО значения подставляются канонически.
3) Для ФИО падеж выбирается по контексту: согласование справа, предлоги и
   предложные биграммы слева, глаголы/краткие причастия, существительные-
   управители, сочинение с предыдущей меткой; хвост-подсказка — жёсткий
   фильтр допустимых падежей; запасной вариант — именительный.
4) Склонение — pymorphy3 с ролями (фамилия/имя/отчество), полом,
   инициалами и несклоняемыми фамилиями. Без pymorphy3 — каноническая форма.

Контракт runner (немодельный режим): stdin {"input": "<JSON-строка>"} →
stdout {"answer": "<JSON-строка>"}. Только стандартная библиотека + pymorphy3.
"""
import json
import re
import sys
from functools import lru_cache

try:
    import pymorphy3
    MORPH = pymorphy3.MorphAnalyzer()
except Exception:  # pymorphy3 недоступен — работаем без склонения
    MORPH = None

CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")
INIT = re.compile(r"^[А-ЯЁA-Z]\.(?:[А-ЯЁA-Z]\.)?$")
PATR_M = re.compile(r"(вич|ич)$", re.I)
PATR_F = re.compile(r"(вна|ична|инична)$", re.I)
CONS_END = re.compile(r"[бвгджзйклмнпрстфхцчшщьъ]$", re.I)
WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+(?:-[А-Яа-яЁёA-Za-z]+)*")
KEY_RE = re.compile(r"^\[(.+?)[ _-](\d+)\]$")

# ---------------------------------------------------------------- морфология

def is_initial(tok: str) -> bool:
    return bool(INIT.match(tok))


def _cap(word: str) -> str:
    if not word:
        return word
    return "-".join(p[:1].upper() + p[1:] for p in word.split("-"))


@lru_cache(maxsize=8192)
def _parse(word: str):
    if MORPH is None:
        return ()
    return tuple(MORPH.parse(word))


def roles(fio: str):
    """Совместимость: (фамилия, имя, отчество) как строки."""
    p = parse_fio(fio)
    toks = p["tokens"]

    def val(i):
        return toks[i] if i is not None else None

    return val(p["surname"]), val(p["name"]), val(p["patronymic"])


def _support(tok: str):
    """Опора pymorphy3 на роли токена: (фамилия, имя, отчество)."""
    surn = name = patr = 0.0
    for p in _parse(tok):
        if "Surn" in p.tag:
            surn = max(surn, p.score)
        if "Name" in p.tag:
            name = max(name, p.score)
        if "Patr" in p.tag:
            patr = max(patr, p.score)
    return surn, name, patr


def parse_fio(fio: str):
    """Роли токенов ФИО: индексы фамилии, имени, отчества (или None).

    Порядок токенов не предполагается: роль выбирается по разборам pymorphy3,
    поэтому «Фамилия И.О.», «И.О. Фамилия», «Иван Петров» и
    «Фамилия Имя Отчество» разбираются одинаково.
    """
    toks = fio.split()
    plain = [i for i, t in enumerate(toks) if not is_initial(t)]
    parsed = {"tokens": toks, "surname": None, "name": None, "patronymic": None}
    if not plain:
        return parsed
    if len(plain) == 1:
        parsed["surname"] = plain[0]
        return parsed
    if len(plain) == 2:
        a, b = plain
        sa, na, pa = _support(toks[a])
        sb, nb, pb = _support(toks[b])
        if pb >= 0.5 and pb >= sb and nb < 0.1:
            parsed["name"], parsed["patronymic"] = a, b
            return parsed
        if (sb > sa and nb <= na) or (sb >= sa and na > nb):
            parsed["surname"], parsed["name"] = b, a
        else:
            parsed["surname"], parsed["name"] = a, b
        return parsed

    patr_candidates = [i for i in plain
                       if PATR_M.search(toks[i]) or PATR_F.search(toks[i])]
    patr = None
    if patr_candidates:
        best = max(patr_candidates, key=lambda i: _support(toks[i])[2])
        if _support(toks[best])[2] > 0.0:
            patr = best
        else:
            patr = patr_candidates[-1]
    parsed["patronymic"] = patr
    rest = [i for i in plain if i != patr]
    if not rest:
        return parsed
    surn = max(rest, key=lambda i: (_support(toks[i])[0], -_support(toks[i])[1]))
    parsed["surname"] = surn
    rest = [i for i in rest if i != surn]
    if rest:
        parsed["name"] = max(rest, key=lambda i: _support(toks[i])[1])
    return parsed


def _gender_from_name(name: str):
    if not name or MORPH is None:
        return None
    parses = _parse(name)
    for x in parses:
        if "Name" in x.tag and x.tag.gender in ("masc", "femn"):
            return x.tag.gender
    for x in parses:
        if x.tag.case == "nomn" and x.tag.gender in ("masc", "femn"):
            return x.tag.gender
    gs = {x.tag.gender for x in parses if x.tag.gender in ("masc", "femn")}
    if len(gs) == 1:
        return gs.pop()
    return None


def gender_of_parsed(parsed, hint: str | None = None) -> str:
    toks = parsed["tokens"]
    pi = parsed["patronymic"]
    if pi is not None:
        if PATR_F.search(toks[pi]):
            return "femn"
        if PATR_M.search(toks[pi]):
            return "masc"
    ni = parsed["name"]
    if ni is not None:
        g = _gender_from_name(toks[ni])
        if g:
            return g
    si = parsed["surname"]
    if si is not None:
        s = toks[si]
        if re.search(r"(ова|ева|ёва|ина|ына|ская|цкая|ая|яя)$", s, re.I):
            return "femn"
        if re.search(r"(ов|ев|ёв|ин|ын|ский|цкий|ой|ый|ий)$", s, re.I):
            return "masc"
    if hint in ("masc", "femn"):
        return hint
    return "masc"


def gender_of(fio: str, hint: str | None = None) -> str:
    return gender_of_parsed(parse_fio(fio), hint)


def _pick_parse(word: str, role: str, gender: str):
    parses = _parse(word)
    if not parses:
        return None

    def score(p) -> int:
        s = 0
        if role == "surname" and "Surn" in p.tag:
            s += 8
        if role == "name" and "Name" in p.tag:
            s += 8
        if role == "patronymic" and "Patr" in p.tag:
            s += 8
        if p.tag.gender == gender:
            s += 4
        if p.tag.case == "nomn":
            s += 2
        if role in ("surname", "name", "patronymic") and p.tag.animacy == "anim":
            s += 1
        if p.tag.POS in ("NOUN", "ADJF"):
            s += 1
        return s

    return max(parses, key=score)


def _inflect_word(word: str, case: str, gender: str, role: str) -> str:
    if is_initial(word) or MORPH is None:
        return word
    if role == "surname" and gender == "femn" and CONS_END.search(word.split("-")[-1]):
        return word  # женская фамилия на согласный не склоняется
    if role == "patronymic" and "-" in word:
        head, _, last = word.rpartition("-")
        return head + "-" + _inflect_word(last, case, gender, role)
    parts = []
    for part in word.split("-"):
        if is_initial(part) or len(part) <= 1:
            parts.append(part)
            continue
        p = _pick_parse(part, role, gender)
        f = p.inflect({case}) if p is not None else None
        parts.append(_cap(f.word) if f else part)
    return "-".join(parts)


def inflect_fio(fio: str, case: str, gender_hint: str | None = None) -> str:
    if case == "nomn" or MORPH is None:
        return fio
    parsed = parse_fio(fio)
    gender = gender_of_parsed(parsed, gender_hint)
    out = []
    for i, t in enumerate(parsed["tokens"]):
        if is_initial(t):
            out.append(t)
            continue
        if i == parsed["surname"]:
            role = "surname"
        elif i == parsed["patronymic"]:
            role = "patronymic"
        elif i == parsed["name"]:
            role = "name"
        else:
            role = "name"
        out.append(_inflect_word(t, case, gender, role))
    return " ".join(out)


# ------------------------------------------------------- распознавание меток

def key_parts(key: str):
    m = KEY_RE.match(key)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def key_pattern(cls: str, num: str) -> re.Pattern:
    words = [re.escape(w) for w in re.split(r"[ _\-]+", cls) if w]
    body = r"[ _\-]+".join(words)
    return re.compile(
        r"(?<![\wА-Яа-яЁё])"
        r"(\*{0,2})"                  # 1 звёзды до
        r"(\[[ \t]*|)"                # 2 открывающая скобка (пробелы только внутри)
        r"(" + body + r")"            # 3 класс
        r"([ _\-]+)"                  # 4 разделитель
        r"(" + num + r")"             # 5 номер
        r"(?!\d)"
        r"([ \t]*\]|)"                # 6 закрывающая скобка (пробелы только внутри)
        r"(\*{0,2})"                  # 7 звёзды после
        r"([а-яё]{0,5})?",            # 8 приписанное окончание
        re.I,
    )


def find_occurrences(reply: str, mapping: dict):
    found = []
    for key in mapping:
        cls, num = key_parts(key)
        if cls is None:
            continue
        rx = key_pattern(cls, num)
        for mm in rx.finditer(reply):
            g = mm.groups()
            s = mm.start() + len(g[0])       # без звёзд слева
            e = mm.end() - len(g[6])         # без звёзд справа, хвост внутри
            tail = g[7] or ""
            found.append((s, e, key, tail))
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    chosen = []
    end = -1
    for s, e, key, tail in found:
        if s >= end:
            chosen.append((s, e, key, tail))
            end = e
    return chosen


# ------------------------------------------------------------- лексикон падежей

PREPS = {
    "от": "gent", "до": "gent", "из": "gent", "без": "gent", "для": "gent",
    "у": "gent", "около": "gent", "возле": "gent", "вокруг": "gent",
    "среди": "gent", "после": "gent", "вследствие": "gent", "ввиду": "gent",
    "вместо": "gent", "кроме": "gent", "мимо": "gent", "ради": "gent",
    "напротив": "gent", "насчёт": "gent", "внутри": "gent", "вне": "gent",
    "свыше": "gent", "сверх": "gent", "по": "datv", "к": "datv", "ко": "datv",
    "согласно": "datv", "благодаря": "datv", "вопреки": "datv",
    "навстречу": "datv", "при": "loct", "о": "loct", "об": "loct",
    "обо": "loct", "с": "ablt", "со": "ablt", "между": "ablt",
    "перед": "ablt", "передо": "ablt", "над": "ablt", "под": "ablt",
    "за": "ablt",
}
PREP_BIGRAMS = {
    ("в", "отсутствие"): "gent", ("на", "имя"): "gent",
    ("на", "обращение"): "gent", ("в", "отношении"): "gent",
    ("в", "адрес"): "gent", ("в", "лице"): "gent", ("от", "имени"): "gent",
    ("за", "счёт"): "gent", ("по", "поводу"): "gent", ("в", "связи"): "gent",
    ("в", "порядке"): "gent", ("в", "течение"): "gent",
    ("в", "результате"): "gent", ("в", "условиях"): "gent",
    ("во", "избежание"): "gent", ("в", "продолжение"): "gent",
    ("дата", "рождения"): "gent", ("на", "основании"): "gent",
    ("в", "силу"): "gent", ("в", "целях"): "gent", ("в", "ходе"): "gent",
    ("в", "рамках"): "gent", ("по", "итогам"): "gent",
    ("в", "области"): "gent", ("в", "пользу"): "gent",
}
PREPS.update({
    "против": "gent", "близ": "gent", "подле": "gent", "вблизи": "gent",
    "наподобие": "gent", "вроде": "gent", "накануне": "gent",
    "посреди": "gent", "касательно": "gent", "относительно": "gent",
    "про": "accs", "через": "accs", "сквозь": "accs", "спустя": "accs",
    "меж": "ablt", "промеж": "ablt",
    "наперекор": "datv", "вслед": "datv", "подобно": "datv", "сродни": "datv",
})
PREP_BIGRAMS.update({
    ("несмотря", "на"): "accs",
    ("невзирая", "на"): "accs",
    ("ответ", "на"): "accs",
    ("в", "противовес"): "datv",
    ("во", "вред"): "datv",
    ("в", "угоду"): "datv",
    ("на", "адрес"): "gent",
    ("на", "счёт"): "gent",
})
NOM_WORDS = {
    "должен", "должна", "должен", "должны", "исполняет", "исполняют",
    "уважаемая", "уважаемый", "уважаемые", "менеджер", "помощник",
    "инициатор", "согласующий", "исполнитель", "сотрудник", "кому",
}
NOM_VERBS = {
    "исполнять", "исполнить", "работать", "числиться", "являться",
}
DAT_WORDS = {
    "признателен", "признательна", "признательны", "благодарен",
    "благодарна", "благодарны",
}
ACC_VERBS = {
    "уполномочивать", "уполномочить", "извещать", "известить", "уведомлять",
    "уведомить", "назначать", "назначить", "включать", "включить",
    "приглашать", "пригласить", "награждать", "наградить", "благодарить",
    "поблагодарить", "утверждать", "утвердить", "обязывать", "обязать",
    "принимать", "принять", "переводить", "перевести", "освобождать",
    "освободить", "отстранять", "отстранить", "вызывать", "вызвать",
    "ознакомить", "ознакамливать", "зачислить", "зачислять", "приглашаем",
    "просить", "попросить", "поздравить", "поздравлять", "согласовать",
    "согласовывать", "проверить", "проверять", "сверить", "сверять",
    "заверить", "заверять", "составить", "составлять", "оформить",
    "оформлять", "подготовить", "подготавливать", "подписать",
    "подписывать", "выставить", "выставлять",
}
DAT_VERBS = {
    "направлять", "направить", "предоставлять", "предоставить", "разрешать",
    "разрешить", "объявлять", "объявить", "поручать", "поручить",
    "предлагать", "предложить", "передавать", "передать", "сообщать",
    "сообщить", "выдавать", "выдать", "вручать", "вручить", "компенсировать",
    "посвящать", "посвятить", "отправить", "отправлять", "выслать",
    "высылать", "оплатить", "оплачивать", "доверять", "доверить",
    "запрещать", "запретить", "предписать", "предписывать", "выделить",
    "выделять", "возместить", "возмещать",
}
ABLT_PARTICIPLES = {
    "согласовать", "подписать", "оформить", "выставить", "заверить",
    "составить", "утвердить", "подготовить", "проверить", "сверить",
}
DAT_PARTICIPLES = {
    "поручать", "поручить", "разрешать", "разрешить", "предлагать",
    "предложить", "передавать", "передать", "доверить", "доверять",
    "запретить", "запрещать", "предписать", "предписывать", "выделить",
    "выделять", "возместить", "возмещать", "направить", "направлять",
    "выдать", "выдавать", "сообщить", "сообщать", "оплатить", "оплачивать",
}
DAT_SHORT_AFTER = {
    "поручено", "предложено", "разрешено", "запрещено", "доверено",
    "предписано", "выделено", "возмещено",
}
GENT_SHORT_AFTER = {
    "учтены", "внесены", "указана", "подтверждены", "проверен", "сверен",
    "отсутствует",
}
NOUN_CUES = {
    "благодарность": ("datv", 5.0),
    "подпись": ("gent", 5.0),
    "замечания": ("gent", 5.0),
    "паспорт": ("gent", 4.0),
    "обращение": ("gent", 4.0),
    "данные": ("gent", 3.0),
    "сведения": ("gent", 3.0),
    "снилс": ("gent", 3.0),
    "рождения": ("gent", 3.0),
    "имя": ("gent", 2.5),
}
FEM_HINTS = {
    "ответственной", "ответственную", "ответственная", "готова", "должна",
    "уважаемая", "признательна", "благодарна", "гражданка", "сотрудница",
    "г-жа", "госпожа", "заявительница", "работница", "уволена", "назначена",
    "принята", "переведена", "награждена", "освобождена", "направлена",
    "уведомлена", "ознакомлена",
}
MASC_HINTS = {
    "ответственным", "ответственного", "ответственный", "готов", "должен",
    "уважаемый", "признателен", "благодарен", "гражданин", "сотрудник",
    "г-н", "господин", "заявитель", "работник", "уволен", "назначен",
    "принят", "переведён", "переведен", "награждён", "награжден",
    "освобождён", "освобожден", "направлен", "уведомлён", "уведомлен",
    "ознакомлен",
}
NOM_RIGHT = {"инициатор", "согласующий", "исполнитель"}
KNOWN_VERB_LEMMAS = (ACC_VERBS | DAT_VERBS | NOM_VERBS
                     | ABLT_PARTICIPLES | DAT_PARTICIPLES)


def verb_lemma(word: str):
    if MORPH is None:
        return None, None
    for p in MORPH.parse(word):
        if p.tag.POS in ("VERB", "INFN", "PRTF", "PRTS", "GRND"):
            return p.normal_form, p.tag.POS
    return None, None


def sentence_bounds(reply: str, s: int, e: int):
    start = 0
    for i in range(s - 1, -1, -1):
        c = reply[i]
        if c in "!?\n;":
            start = i + 1
            break
        if c == "." and not (i - 1 >= 0 and i + 1 < len(reply)
                             and reply[i - 1].isdigit() and reply[i + 1].isdigit()):
            start = i + 1
            break
    end = len(reply)
    for i in range(e, len(reply)):
        c = reply[i]
        if c in "!?\n;":
            end = i
            break
        if c == "." and not (i - 1 >= 0 and i + 1 < len(reply)
                             and reply[i - 1].isdigit() and reply[i + 1].isdigit()):
            end = i
            break
    return start, end


def context_words(reply: str, start: int, end: int, skip):
    """Слова в [start, end), кроме перекрывающих метки."""
    words = []
    for m in WORD_RE.finditer(reply, start, end):
        if any(m.start() < b and m.end() > a for a, b in skip):
            continue
        words.append((m.start(), m.end(), m.group(0).lower()))
    return words


def _add(scores, case, w):
    scores[case] += w


def _top_parse(word: str):
    ps = _parse(word)
    return ps[0] if ps else None


def _is_acc_np(word: str) -> bool:
    for p in _parse(word)[:3]:
        if (p.tag.POS in ("NOUN", "ADJF", "PRTF", "NUMR")
                and p.tag.case in ("accs", "nomn")):
            return True
    return False


def _comma_before(reply, left, s) -> bool:
    if reply is None or s is None or not left:
        return False
    return bool(re.search(r"[,;:—–]", reply[left[-1][1]:s]))


def score_case(left, right, reply=None, s=None):
    scores = {c: 0.0 for c in CASES}
    lwords = [w for _, _, w in left]
    rwords = [w for _, _, w in right]

    # слева пусто — начало строки/таблицы/абзаца: именительный
    if not left:
        _add(scores, "nomn", 4.0)

    # союз и сочинение обрабатываются вызывающим кодом (копирование падежа)

    last = lwords[-1] if lwords else ""
    prev = lwords[-2] if len(lwords) >= 2 else ""

    if last in PREPS:
        _add(scores, PREPS[last], 4.0)
    if last == "кому":
        _add(scores, "datv", 6.0)
    if last in NOM_WORDS:
        _add(scores, "nomn", 5.0)
    if last in DAT_WORDS:
        _add(scores, "datv", 5.0)
    if len(lwords) >= 2 and (prev, last) in PREP_BIGRAMS:
        _add(scores, PREP_BIGRAMS[(prev, last)], 5.0)

    for _, _, w in left[-3:]:
        cue = NOUN_CUES.get(w)
        if cue:
            _add(scores, cue[0], cue[1])

    # ближайший глагол/причастие слева (не дальше двух слов)
    for dist, w in enumerate(reversed(lwords[-2:]), start=1):
        lemma, pos = verb_lemma(w)
        if lemma is None:
            continue
        if pos == "PRTS":
            if w in DAT_SHORT_AFTER or lemma in DAT_PARTICIPLES:
                _add(scores, "datv", 5.0)
            elif lemma in ABLT_PARTICIPLES:
                _add(scores, "ablt", 5.0)
            elif lemma in ACC_VERBS:
                _add(scores, "accs", 3.0)
            elif lemma in DAT_VERBS:
                _add(scores, "datv", 3.0)
        elif lemma in ACC_VERBS:
            _add(scores, "accs", 3.0)
        elif lemma in DAT_VERBS:
            _add(scores, "datv", 3.0)
        elif lemma in NOM_VERBS:
            _add(scores, "nomn", 3.0)
        break

    # правая подсказка
    r0 = rwords[0] if rwords else ""
    r1 = rwords[1] if len(rwords) >= 2 else ""
    if r0:
        if r0.startswith("ответственн"):
            _add(scores, "accs", 5.0)
        if r0 in DAT_SHORT_AFTER:
            _add(scores, "datv", 5.0)
        if r0 in ("ежегодный", "очередной", "ежегодного", "очередного"):
            _add(scores, "datv", 4.0)
        if (r0, r1) == ("на", "адрес"):
            _add(scores, "datv", 4.0)
        if (r0, r1) == ("в", "состав"):
            _add(scores, "accs", 4.0)
        if r0 in NOM_RIGHT:
            _add(scores, "nomn", 5.0)
        if r0 in GENT_SHORT_AFTER:
            _add(scores, "gent", 3.0)
        if r0 in ("переданы", "направлены"):
            if r1 in ("в", "на", "для"):
                _add(scores, "gent", 3.0)
            else:
                _add(scores, "datv", 2.0)

    # --- обобщённые правила для конструкций вне лексикона train
    if last:
        p0 = _top_parse(last)
        if p0 is not None and p0.tag.POS == "NOUN" and p0.tag.case in CASES:
            # существительное-управитель: неодушевлённое → родительный
            # («по заявлению …», «за подписью …»), одушевлённое — приложение
            # в том же падеже («директору …», «директором …»).
            if p0.tag.animacy == "inan":
                _add(scores, "gent", 2.5)
            elif p0.tag.animacy == "anim":
                _add(scores, p0.tag.case, 2.0)
        elif last == "на":
            _add(scores, "accs", 2.5)
        else:
            lemma, pos = verb_lemma(last)
            if (lemma is not None and lemma not in KNOWN_VERB_LEMMAS
                    and pos in ("VERB", "INFN")
                    and not re.search(r"(ся|сь)$", last, re.I)
                    and not _comma_before(reply, left, s)):
                if r0 and _is_acc_np(r0):
                    _add(scores, "datv", 2.5)
                else:
                    _add(scores, "accs", 1.5)
    return scores


def gender_hint_of(left, right):
    words = [w for _, _, w in left] + [w for _, _, w in right]
    fem = any(w in FEM_HINTS or w.startswith("ответственн") and w.endswith("ой") for w in words)
    masc = any(w in MASC_HINTS for w in words)
    if fem and not masc:
        return "femn"
    if masc and not fem:
        return "masc"
    return None


def allowed_by_tail(canon: str, tail: str):
    """Падежи, в которых фамилия из canon оканчивается на хвост-подсказку.

    Хвост в данных приписан к gold-форме фамилии, а не к первому токену
    значения: при форматах «И. О. Фамилия» проверять надо именно фамилию.
    """
    if not tail or MORPH is None:
        return None
    parsed = parse_fio(canon)
    si = parsed["surname"] if parsed["surname"] is not None else 0
    allowed = []
    for c in CASES:
        form = inflect_fio(canon, c)
        toks = form.split()
        if si < len(toks) and toks[si].lower().endswith(tail.lower()):
            allowed.append(c)
    return allowed or None


def resolve_case(reply: str, core, canon: str, skip, prev_case, prev_end, tail):
    s, e = core
    sent_s, sent_e = sentence_bounds(reply, s, e)
    left = context_words(reply, sent_s, s, skip)
    right = context_words(reply, e, sent_e, skip)

    hint = gender_hint_of(left, right)
    scores = score_case(left, right, reply, s)
    allowed = allowed_by_tail(canon, tail)

    # сочинение: падеж непосредственно предшествующей метки
    if left and left[-1][2] in ("и", "или", "либо") and prev_case is not None:
        between = reply[prev_end:left[-1][0]]
        if not WORD_RE.search(between):
            if allowed is None or prev_case in allowed:
                return prev_case, hint

    def pick(cases):
        best = None
        best_score = -1.0
        for c in CASES:
            if c not in cases:
                continue
            if scores[c] > best_score:
                best, best_score = c, scores[c]
        if best is None or best_score <= 0.0:
            best = "nomn" if no_left(left) else "nomn"
        return best

    if allowed is not None:
        return pick(set(allowed)), hint
    return pick(set(CASES)), hint


def no_left(left) -> bool:
    return not left


# ------------------------------------------------------------------ разбор

def solve_unmask(task: dict) -> str:
    mapping = task.get("mapping") or {}
    reply = task.get("reply") or ""
    occ = find_occurrences(reply, mapping)
    skip = [(s, e) for s, e, _, _ in occ]
    out = []
    pos = 0
    prev_case = None
    prev_end = -1
    for s, e, key, tail in occ:
        if s < pos:
            continue
        out.append(reply[pos:s])
        value = mapping[key]
        cls, _ = key_parts(key)
        label = (cls or "").upper().replace(" ", "_")
        if label == "ФИО" and MORPH is not None:
            case, hint = resolve_case(reply, (s, e), value, skip, prev_case, prev_end, tail)
            repl = inflect_fio(value, case, hint)
            prev_case = case
        else:
            repl = value
            prev_case = None
        out.append(repl)
        pos = e
        prev_end = e
    out.append(reply[pos:])
    return json.dumps({"text": "".join(out)}, ensure_ascii=False)


# ------------------------------------------------------------ mask (baseline)

D = r"(?<!\d)"
ND = r"(?!\d)"
UP = "А-ЯЁ"
LO = "а-яё"

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("ТЕЛЕФОН", re.compile(D + r"(?:\+7|8)[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}" + ND)),
    ("СНИЛС", re.compile(D + r"\d{3}-\d{3}-\d{3}[\s-]\d{2}" + ND)),
    ("КАРТА", re.compile(D + r"\d{4}([\s-]?)\d{4}\1\d{4}\1\d{4}" + ND)),
    ("СЧЕТ", re.compile(D + r"408\d{17}" + ND)),
    ("ИНН", re.compile(D + r"\d{12}" + ND)),
    ("ПАСПОРТ", re.compile(D + r"\d{2}\s?\d{2}\s(?:№\s?)?\d{6}" + ND)),
    ("ДАТА_РОЖДЕНИЯ", re.compile(r"(?:дата рождения|родил(?:ся|ась))[:\s]+(\d{2}\.\d{2}\.\d{4})", re.I)),
    ("ДАТА_РОЖДЕНИЯ", re.compile(D + r"(\d{2}\.\d{2}\.\d{4})\s?г\.\s?р\.")),
    ("ФИО", re.compile(rf"[{UP}][{LO}]+(?:-[{UP}][{LO}]+)?\s[{UP}]\.\s?[{UP}]\.?")),
    ("ФИО", re.compile(rf"[{UP}]\.\s?[{UP}]\.\s?[{UP}][{LO}]+")),
    ("ФИО", re.compile(rf"[{UP}][{LO}]+\s[{UP}][{LO}]+\s[{UP}][{LO}]+(?:вич|вна|ична|ич)[{LO}]{{0,3}}\b")),
    ("АДРЕС", re.compile(r"(?:ул\.|улица|пр-т|проспект|пер\.|переулок)\s[^,\n]+,\s(?:д\.|дом)\s?\d+[^\n,]*"
                        r"(?:,\s(?:кв\.|квартира)\s?\d+)?")),
]


def mask_text(text: str) -> dict:
    spans = []
    for label, rx in PATTERNS:
        for m in rx.finditer(text):
            g = 1 if rx.groups and m.group(1) and label == "ДАТА_РОЖДЕНИЯ" else 0
            spans.append((m.start(g), m.end(g), label))
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    chosen, end = [], -1
    for sp in spans:
        if sp[0] >= end:
            chosen.append(sp)
            end = sp[1]
    numbering = {}
    counters = {}
    out, reps, pos = [], [], 0
    for a, b, label in chosen:
        orig = text[a:b]
        key = (label, orig)
        if key not in numbering:
            counters[label] = counters.get(label, 0) + 1
            numbering[key] = counters[label]
        ph = f"[{label}_{numbering[key]}]"
        out.append(text[pos:a])
        out.append(ph)
        reps.append({"placeholder": ph, "original": orig})
        pos = b
    out.append(text[pos:])
    return {"masked_text": "".join(out), "replacements": reps}


def solve(task_input: str) -> str:
    task = json.loads(task_input)
    if task.get("task") == "mask":
        return json.dumps(mask_text(task.get("text", "")), ensure_ascii=False)
    return solve_unmask(task)


def main() -> None:
    payload = json.load(sys.stdin)
    print(json.dumps({"answer": solve(payload["input"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
