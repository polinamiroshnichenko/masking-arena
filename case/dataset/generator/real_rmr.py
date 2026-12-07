"""Реальная часть данных v3 (ADR-0011): redmadrobot-rnd/pii_train (MIT) в схеме кейса.

    python -I -m case.dataset.generator.real_rmr IN.csv OUT.jsonl   (из корня репозитория)

Схема кейса не меняется — разметка источника переводится в неё:
- FIRST/LAST/MIDDLE_NAME → ФИО; соседние части имени (между ними только пробел/пунктуация) — одна сущность;
- части адреса, сгруппированные по соседству, → АДРЕС, если в группе есть улица или дом; отдельные
  город/регион/страна/район → нейтральная зона (ignore): по схеме кейса это не ПДн, но и не штрафуется;
- PHONE, EMAIL, PASSPORT, INN, SNILS, CREDIT_CARD → одноимённые классы;
- OMS, DRIVER_LICENSE, MILITARY_ID, BIRTH_CERTIFICATE, URL, IP_ADDRESS → ignore (классов нет в кейсе);
- даты и 20-значные числа вне разметки → ignore: источник не размечает даты рождения и счета, а в кейсе
  это ПДн — без этого верная маска считалась бы ошибкой;
- фамилии классиков и известных лиц (как дистракторы генератора) → ignore.
Семейство строки — нормализованный шаблон (сущности → тип, цифры → 0, нижний регистр): одинаковые шаблоны
синтетической части источника попадают в один split.
"""

from __future__ import annotations

import csv
import json
import re
import sys

MAP = {
    "FIRST_NAME": "ФИО",
    "LAST_NAME": "ФИО",
    "MIDDLE_NAME": "ФИО",
    "PHONE": "ТЕЛЕФОН",
    "EMAIL": "EMAIL",
    "PASSPORT": "ПАСПОРТ",
    "INN": "ИНН",
    "SNILS": "СНИЛС",
    "CREDIT_CARD": "КАРТА",
}
NAME = {"FIRST_NAME", "LAST_NAME", "MIDDLE_NAME"}
LOC = {"COUNTRY", "REGION", "DISTRICT", "CITY", "STREET", "HOUSE"}
FAMOUS = {
    "пушкин",
    "чехов",
    "толстой",
    "толстого",
    "ломоносов",
    "менделеев",
    "гагарин",
    "королёв",
    "королев",
    "достоевский",
    "есенин",
    "булгаков",
    "суворов",
    "лермонтов",
    "гоголь",
    "тургенев",
    "шишкин",
    "высоцкий",
    "пушкина",
    "чехова",
    "ломоносова",
    "менделеева",
    "гагарина",
    "достоевского",
    "есенина",
    "булгакова",
    "суворова",
    "лермонтова",
    "гоголя",
    "тургенева",
    "шишкина",
    "высоцкого",
    "ленин",
    "ленина",
    "сталин",
    "сталина",
    "путин",
    "путина",
    "петр",
    "пётр",
    "наполеон",
    "эйнштейн",
    "ньютон",
    "шекспир",
    "моцарт",
}
DATE_RE = re.compile(
    r"(?<!\d)\d{1,2}\s?[./-]\s?\d{1,2}\s?[./-]\s?(?:\d{4}|\d{2})(?!\d)|(?<!\d)\d{1,2}\s+(?:января|февраля|"
    r"марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+\d{4}"
)
ACC_RE = re.compile(r"(?<!\d)\d{20}(?!\d)")
NUM_RE = re.compile(r"(?<![\d-])\d[\d \-]{8,22}\d(?![\d-])")
EMAIL_RE = re.compile(r"[\w.+-]+\s?@\s?[\w-]+(?:\s?\.\s?[\w-]+)+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[\s(‑-]*\d{3}[\s)‑-]*\d{3}[\s‑-]*\d{2}[\s‑-]*\d{2}(?!\d)")
JOIN_GAP = re.compile(r"[ \-–]{0,3}")  # между частями одной сущности (серия и номер паспорта): пробел или дефис


def _inn_ok(d: list[int]) -> bool:
    def ck(w: list[int], k: int) -> int:
        return sum(a * b for a, b in zip(w, d[:k], strict=False)) % 11 % 10

    if len(d) == 10:
        return ck([2, 4, 10, 3, 5, 9, 4, 6, 8], 9) == d[9]
    if len(d) == 12:
        return ck([7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 10) == d[10] and ck([3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 11) == d[11]
    return False


def _luhn_ok(d: list[int]) -> bool:
    # Лун: удваивается каждая вторая цифра справа (для 16 цифр — цифры на чётных позициях слева)
    s = sum((2 * x - 9 if 2 * x > 9 else 2 * x) if i % 2 == len(d) % 2 else x for i, x in enumerate(d))
    return len(d) == 16 and s % 10 == 0


def _snils_ok(d: list[int]) -> bool:
    if len(d) != 11:
        return False
    s = sum(x * (9 - i) for i, x in enumerate(d[:9])) % 101
    return (0 if s == 100 else s) == d[9] * 10 + d[10]


def checksum_number(m: re.Match) -> bool:
    """Номер с верной контрольной суммой ИНН/СНИЛС/карты — по схеме кейса ПДн, даже если источник не разметил."""
    d = [int(c) for c in re.sub(r"\D", "", m.group())]
    return _inn_ok(d) or _luhn_ok(d) or _snils_ok(d)


def align(text: str, toks: list[str]) -> list[tuple[int, int]]:
    low = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    pos, out = 0, []
    for t in toks:
        i = low.find(t.lower(), pos)
        if i < 0:
            raise ValueError(t)
        out.append((i, i + len(t)))
        pos = i + len(t)
    return out


def group(ents: list[list], text: str, kinds: set[str], max_gap: int) -> list[list[list]]:
    out: list[list[list]] = []
    for e in ents:
        if e[2] not in kinds:
            continue
        if out and e[0] - out[-1][-1][1] <= max_gap and not re.search(r"[\w]{4,}", text[out[-1][-1][1] : e[0]]):
            out[-1].append(e)
        else:
            out.append([e])
    return out


def convert(text: str, toks: list[str], tags: list[str]) -> dict:
    offs = align(text, toks)
    ents: list[list] = []
    for (a, b), tag in zip(offs, tags, strict=True):
        if tag == "O":
            continue
        bio, typ = tag.split("-", 1)
        # «+» и «79161234567», «2314» и «556677» источник иногда размечает двумя B подряд — это одна сущность
        # (в схеме кейса паспорт — серия и номер вместе); имена и адреса склеивает group()
        joined = (
            typ not in NAME and typ not in LOC and bool(JOIN_GAP.fullmatch(text[ents[-1][1] : a])) if ents else False
        )
        if not ents or ents[-1][2] != typ or (bio == "B" and a != ents[-1][1] and not joined):
            ents.append([a, b, typ])
        else:
            ents[-1][1] = b
    spans, ignore, eid = [], [], 0
    for g in group(ents, text, NAME, 3):
        if any(text[a:b].lower() in FAMOUS for a, b, t in g if t == "LAST_NAME"):
            ignore += [{"start": a, "end": b, "label": "FAMOUS"} for a, b, _ in g]
            continue
        spans += [{"start": a, "end": b, "label": "ФИО", "entity": eid} for a, b, _ in g]
        eid += 1
    for g in group(ents, text, LOC, 14):
        if any(t in ("STREET", "HOUSE") for _, _, t in g):
            spans += [{"start": a, "end": b, "label": "АДРЕС", "entity": eid} for a, b, _ in g]
            eid += 1
        else:
            ignore += [{"start": a, "end": b, "label": t} for a, b, t in g]
    for a, b, t in ents:
        if t in NAME or t in LOC:
            continue
        if t in MAP:
            spans.append({"start": a, "end": b, "label": MAP[t], "entity": eid})
            eid += 1
        else:
            ignore.append({"start": a, "end": b, "label": t})
    # брак разметки источника — строка отбрасывается: спан без букв и цифр, граница режет слово или число
    # (ISBN, DOI, номер накладной как телефон), цифры в ФИО (логины), телефон короче 7 цифр
    for s in spans:
        a, b, seg = s["start"], s["end"], text[s["start"] : s["end"]]
        if (
            not re.search(r"\w", seg)
            or (a > 0 and text[a - 1].isalnum())
            or (b < len(text) and text[b].isalnum())
            or (b + 1 < len(text) and text[b] in "-." and text[b + 1].isdigit())
            or (a > 1 and text[a - 1] == "-" and text[a - 2].isdigit())
            or (s["label"] == "ФИО" and re.search(r"\d", seg))
            or (s["label"] == "ТЕЛЕФОН" and len(re.sub(r"\D", "", seg)) < 7)
        ):
            raise ValueError(f"source label noise: {s['label']} {seg!r}")
    taken = [(s["start"], s["end"]) for s in spans + ignore]
    for rx, lbl, ok in (
        (DATE_RE, "DATE?", None),
        (ACC_RE, "ACCOUNT?", None),
        (NUM_RE, "UNLABELED_ID?", checksum_number),
        (EMAIL_RE, "UNLABELED_EMAIL?", None),
        (PHONE_RE, "UNLABELED_PHONE?", None),
    ):
        for m in rx.finditer(text):
            if ok and not ok(m):
                continue
            if not any(a < m.end() and m.start() < b for a, b in taken):
                ignore.append({"start": m.start(), "end": m.end(), "label": lbl})
                taken.append((m.start(), m.end()))
    norm = text
    for a, b, t in sorted(ents, reverse=True):
        norm = norm[:a] + f"<{t}>" + norm[b:]
    family = re.sub(r"\s+", " ", re.sub(r"\d", "0", norm.lower())).strip()
    return {
        "text": text,
        "spans": sorted(spans, key=lambda s: s["start"]),
        "ignore": sorted(ignore, key=lambda s: s["start"]),
        "family": family,
    }


def main() -> None:
    csv.field_size_limit(10**8)
    rows, bad = [], 0
    for n, r in enumerate(csv.DictReader(open(sys.argv[1], encoding="utf-8"))):
        try:
            c = convert(r["text"], json.loads(r["tokens"]), json.loads(r["ner_tags"]))
        except ValueError:
            bad += 1
            continue
        rows.append({"row": n, **c})
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fams = len({r["family"] for r in rows})
    print(json.dumps({"converted": len(rows), "misaligned": bad, "families": fams}, ensure_ascii=False))


if __name__ == "__main__":
    main()
