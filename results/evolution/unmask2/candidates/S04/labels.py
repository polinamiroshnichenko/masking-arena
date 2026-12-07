"""Поиск и разбор искажённых меток `[КЛАСС_n]` в ответе LLM (unmask).

Только стандартная библиотека. Модуль общий для prepare.py и solve.py.
"""
import json
import re

# Класс в метке может быть записан с искажениями: `[ФИО_1]`, `ФИО_1`,
# `[ФИО-1]`, `[ФИО 1]`, `[фио_1]`, `[ДАТА РОЖДЕНИЯ 1]`, `**[ФИО_3]**`.
_OTHER = (
    r"(?:ДАТА[\s_\-]*РОЖДЕНИЯ|EMAIL|ТЕЛЕФОН|АДРЕС|ПАСПОРТ|"
    r"СНИЛС|ИНН|КАРТА|СЧЕТ)"
)
_FIO = r"ФИО"
_BODY_FIO = rf"{_FIO}[\s_\-]*\d{{1,2}}"
_BODY_OTHER = rf"{_OTHER}[\s_\-]*\d{{1,2}}"
# Приписанное окончание — только у ФИО: строчные русские буквы вплотную
# к закрывающей скобке (или к цифрам у метки без скобок).
_TAILS = (
    "ыми|ими|ого|его|ому|ему|ою|ею|ых|их|ой|ый|ий|ая|яя|ом|ем|ым|им|"
    "ов|ев|ам|ям|ах|ях|а|у|е|ы|и|я|ю"
)
_NOT_LETTER_BEFORE = r"(?<![А-Яа-яЁёA-Za-z])"
_NOT_ALNUM_AFTER = r"(?![А-Яа-яЁёA-Za-z0-9])"
_LABEL = re.compile(
    rf"(?:\[{_BODY_FIO}\](?:{_TAILS})(?![а-яёА-ЯЁ])"
    rf"|{_NOT_LETTER_BEFORE}{_BODY_FIO}(?:{_TAILS})(?![А-Яа-яЁёA-Za-z0-9])"
    rf"|\[{_BODY_FIO}\]"
    rf"|\[{_BODY_OTHER}\]"
    rf"|{_NOT_LETTER_BEFORE}{_BODY_FIO}{_NOT_ALNUM_AFTER}"
    rf"|{_NOT_LETTER_BEFORE}{_BODY_OTHER}{_NOT_ALNUM_AFTER})",
    re.IGNORECASE,
)
_PARSE = re.compile(
    rf"^(?P<cls>{_FIO}|{_OTHER})[\s_\-]*(?P<idx>\d{{1,2}})"
    rf"(?P<tail>[а-яё]{{1,4}})?$",
    re.IGNORECASE,
)
_TAIL = re.compile(r"^[а-яё]{1,4}$")
_CANON_KEY = re.compile(r"^\[(?P<cls>[^\]]+)_(?P<idx>\d+)\]$")
_CYR = re.compile(r"[А-Яа-яЁё]")
_NAME_LIKE = re.compile(r"^[А-ЯЁA-Z][А-Яа-яЁёA-Za-z.\s\-]{0,80}$")
KNOWN_TAILS = {
    "а", "у", "е", "ы", "и", "я", "ю", "ой", "ый", "ий", "ая", "яя",
    "ом", "ем", "ым", "им", "ого", "его", "ому", "ему", "ою", "ею",
    "ых", "их", "ыми", "ими", "ов", "ев", "ам", "ям", "ах", "ях",
}


def normalize_class(raw: str) -> str:
    """`дата рождения` / `ДАТА-РОЖДЕНИЯ` → `ДАТА_РОЖДЕНИЯ`."""
    return re.sub(r"[\s_\-]+", "_", raw.strip()).upper()


def parse_surface(surface: str):
    """Разбирает поверхность метки → (класс, номер, хвост) или None."""
    s = surface.strip()
    tail = ""
    if s.startswith("["):
        close = s.find("]")
        if close >= 0:
            body, tail = s[1:close], s[close + 1:]
        else:
            body = s[1:]
    else:
        body = s
    m = _PARSE.fullmatch(body)
    if not m:
        return None
    cls = normalize_class(m.group("cls"))
    idx = int(m.group("idx"))
    attached = m.group("tail") or ""
    if attached and not tail:
        tail = attached
    tail = tail.strip()
    if tail and not (_TAIL.fullmatch(tail) and tail in KNOWN_TAILS):
        tail = ""
    return cls, idx, tail


def canonical_map(mapping: dict) -> dict[tuple[str, int], str]:
    result: dict[tuple[str, int], str] = {}
    for key, value in mapping.items():
        m = _CANON_KEY.fullmatch(key.strip())
        if m:
            result[(normalize_class(m.group("cls")), int(m.group("idx")))] = value
    return result


def lookup(canon: dict[tuple[str, int], str], cls: str, idx: int) -> str | None:
    if (cls, idx) in canon:
        return canon[(cls, idx)]
    same = {i: v for (c, i), v in canon.items() if c == cls}
    if not same:
        return None
    if len(set(same.values())) == 1:
        return next(iter(same.values()))
    nearest = min(same, key=lambda i: abs(i - idx))
    return same[nearest]


def find_labels(reply: str):
    """Возвращает список вхождений: dict(surface, start, end, cls, idx, tail)."""
    found = []
    for m in _LABEL.finditer(reply):
        parsed = parse_surface(m.group(0))
        if parsed is None:
            continue
        cls, idx, tail = parsed
        found.append({
            "surface": m.group(0),
            "start": m.start(),
            "end": m.end(),
            "cls": cls,
            "idx": idx,
            "tail": tail,
        })
    return found


def split_segments(reply: str, occurrences) -> list[str]:
    segments, pos = [], 0
    for occ in occurrences:
        segments.append(reply[pos:occ["start"]])
        pos = occ["end"]
    segments.append(reply[pos:])
    return segments


def annotation(reply: str, mapping: dict) -> str:
    """Компактная подсказка модели: все найденные вхождения по порядку."""
    occurrences = find_labels(reply)
    canon = canonical_map(mapping)
    if not occurrences:
        return "Метки в reply не найдены; верни текст без изменений."
    lines = [
        "Найденные метки в reply (в порядке текста). Для ФИО в mapping дана "
        "исходная форма; падеж определи по контексту. Хвост после скобки — "
        "окончание фамилии в нужной форме.",
    ]
    for n, occ in enumerate(occurrences, 1):
        value = lookup(canon, occ["cls"], occ["idx"])
        tail = f'; хвост «{occ["tail"]}»' if occ["tail"] else ""
        exact = "" if occ["cls"] == "ФИО" else " (значение подставить без склонения)"
        lines.append(
            f'{n}. {occ["surface"]} → {occ["cls"]}[{occ["idx"]}] = '
            f'«{value if value is not None else "?"}»{tail}{exact}'
        )
    return "\n".join(lines)


def load_input(raw: str) -> dict:
    task = json.loads(raw)
    if not isinstance(task, dict) or not isinstance(task.get("reply"), str):
        raise ValueError("invalid unmask input")
    return task


def _norm(s: str) -> str:
    return " ".join(s.replace("ё", "е").replace("Ё", "Е").split())


def _fio_value_ok(value: str, surface: str, canonical: str) -> bool:
    text = value.strip()
    if not text or text == surface.strip():
        return False
    if _LABEL.search(text):
        return False
    if not _CYR.search(text):
        return False
    if not _NAME_LIKE.fullmatch(text):
        return False
    limit = max(48, 3 * len(canonical))
    return len(text) <= limit


def gap_ok(gap: str, surface: str, canonical: str | None) -> bool:
    return _fio_value_ok(gap, surface, canonical or "")


def _gap_score(gap: str, cls: str, surface: str, value: str | None) -> int:
    """Насколько правдоподобно модель заменила это вхождение (выбор DP-пути)."""
    if cls != "ФИО":
        if value is not None and _norm(gap) == _norm(value):
            return 2
        if gap.strip() == surface.strip():
            return -2
        return 0
    if _fio_value_ok(gap, surface, value or ""):
        return 2 if _norm(gap) != _norm(value or "") else 1
    return -2


def align_values(model_text: str, segments: list[str], occurrences, canon):
    """Разбирает ответ модели как seg0 v1 seg1 ... vk segk.

    Возвращает список вставок либо None, если текст модели не сохранил
    неизменные куски. Среди разборов выбирает самый правдоподобный по заменам.
    """
    if len(segments) == 1:
        return [] if model_text == segments[0] else None
    first = segments[0]
    if not model_text.startswith(first):
        return None
    states: dict[int, tuple[int, list[str]]] = {len(first): (0, [])}
    k = len(occurrences)
    for i in range(1, k + 1):
        seg = segments[i]
        last = i == k
        nxt: dict[int, tuple[int, list[str]]] = {}
        for pos, (score, gaps) in states.items():
            if last:
                q = len(model_text) - len(seg)
                candidates = [q] if q >= pos and model_text.endswith(seg) else []
            else:
                candidates, at = [], model_text.find(seg, pos)
                while at != -1 and len(candidates) < 64:
                    candidates.append(at)
                    at = model_text.find(seg, at + 1)
            for q in candidates:
                if q < pos:
                    continue
                gap = model_text[pos:q]
                occ = occurrences[i - 1]
                value = canon.get((occ["cls"], occ["idx"]))
                add = _gap_score(gap, occ["cls"], occ["surface"], value)
                end = q + len(seg)
                known = nxt.get(end)
                if known is None or score + add > known[0]:
                    nxt[end] = (score + add, gaps + [gap])
        states = nxt
        if not states:
            return None
    best = max(states.values(), key=lambda item: item[0])
    return best[1]


def build_answer(input_raw: str, model_text: str | None) -> str:
    """Собирает итоговый текст; вне меток — строго исходный reply.

    Не-ФИО значения берутся из mapping детерминированно. Для ФИО берётся
    форма, предложенная моделью, если она правдоподобна; иначе — исходная.
    """
    task = load_input(input_raw)
    reply = task["reply"]
    mapping = task.get("mapping") or {}
    canon = canonical_map(mapping)
    occurrences = find_labels(reply)
    segments = split_segments(reply, occurrences)
    values: list[str | None] = [None] * len(occurrences)
    if model_text is not None and occurrences:
        gaps = align_values(model_text, segments, occurrences, canon)
        if gaps is not None:
            for i, occ in enumerate(occurrences):
                value = lookup(canon, occ["cls"], occ["idx"])
                if occ["cls"] != "ФИО":
                    values[i] = value
                elif gap_ok(gaps[i], occ["surface"], value):
                    values[i] = gaps[i].strip()
    for i, occ in enumerate(occurrences):
        if values[i] is None:
            values[i] = lookup(canon, occ["cls"], occ["idx"])
        if values[i] is None:
            values[i] = occ["surface"]
    out, pos = [], 0
    for i, occ in enumerate(occurrences):
        out.append(reply[pos:occ["start"]])
        out.append(values[i])
        pos = occ["end"]
    out.append(reply[pos:])
    return json.dumps({"text": "".join(out)}, ensure_ascii=False)


def name_ok(value: str, surface: str, canonical: str) -> bool:
    """Публичная проверка правдоподобной падежной формы ФИО."""
    return _fio_value_ok(value, surface, canonical)


def build_draft(reply: str, occurrences, canon):
    """Черновик: все метки заменены значениями из mapping без склонения.

    Возвращает (draft, places), где places — по вхождению: номер, позиция в
    draft, вставленный текст, класс, индекс и приписанный хвост.
    """
    out: list[str] = []
    places = []
    pos = 0
    draft_pos = 0
    for i, occ in enumerate(occurrences):
        chunk = reply[pos:occ["start"]]
        out.append(chunk)
        draft_pos += len(chunk)
        value = lookup(canon, occ["cls"], occ["idx"])
        if value is None:
            value = occ["surface"]
        out.append(value)
        places.append({
            "i": i,
            "start": draft_pos,
            "text": value,
            "cls": occ["cls"],
            "idx": occ["idx"],
            "tail": occ["tail"],
        })
        draft_pos += len(value)
        pos = occ["end"]
    out.append(reply[pos:])
    return "".join(out), places


def draft_context(draft: str, places, radius: int = 45) -> dict:
    """Контекст для модели: черновик и подсказки по вхождениям ФИО."""
    names = []
    for place in places:
        if place["cls"] != "ФИО":
            continue
        start = place["start"]
        text = place["text"]
        names.append({
            "i": place["i"],
            "canonical": text,
            "tail": place["tail"],
            "before": draft[max(0, start - radius):start],
            "after": draft[start + len(text):start + len(text) + radius],
        })
    return {"draft": draft, "names": names}
