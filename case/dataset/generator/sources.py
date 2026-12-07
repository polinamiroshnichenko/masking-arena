"""Открытые источники значений для генератора v2 (ADR-0009). Только загрузка и нормализация.

- ФИО: словарь OpenCorpora (CC BY-SA 3.0) через pymorphy3 + pymorphy3-dicts-ru 2.4.417150.4580142 —
  фамилии, имена, отчества и все их падежные формы из словаря, без самописного склонения.
- Города, регионы, районы, индексы: hflabs/city (CC BY-SA 4.0, по списку городов Википедии и ФИАС).
- Типы адресных объектов: hflabs/socrbase (таблица SOCRBASE ФИАС, открытые данные ФНС).
- Подразделения, выдающие паспорта, и их коды: hflabs/fms-unit (CC BY-SA 4.0).
Версии справочников — external/datasets/VERSIONS.txt.
"""
from __future__ import annotations

import csv
import functools
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "external" / "datasets"
CASES = ("nom", "gen", "dat", "acc", "ins", "prep")
_GR = {"nom": "nomn", "gen": "gent", "dat": "datv", "acc": "accs", "ins": "ablt", "prep": "loct"}


@functools.cache
def morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


def _cap(w: str) -> str:
    return "-".join(p[:1].upper() + p[1:] for p in w.split("-"))


def declension(lemma: str, tag: str, gender: str) -> dict[str, str] | None:
    """Падежные формы слова lemma (Surn/Name/Patr) для рода gender ('m'/'f') по словарю OpenCorpora."""
    g = "masc" if gender == "m" else "femn"
    for p in morph().parse(lemma.lower()):
        if tag in p.tag and "sing" in p.tag and "nomn" in p.tag:
            base = p.inflect({"nomn", g, "sing"}) or (p if g in p.tag else None)
            if base is None:
                continue
            out = {}
            for c in CASES:
                f = base.inflect({_GR[c], g, "sing"}) or base.inflect({_GR[c]})
                if f is None:
                    return None
                out[c] = _cap(f.word)
            return out
    return None


@functools.cache
def lexicon(tag: str) -> tuple[str, ...]:
    """Леммы (им. п., ед. ч.) с тегом tag из словаря: Surn — мужская форма, Name/Patr — любые."""
    seen = set()
    for word, t, _normal, _para, _idx in morph().dictionary.iter_known_words():
        if tag in t and "nomn" in t and "sing" in t and (tag != "Surn" or "masc" in t):
            if 3 <= len(word) <= 16 and word.replace("-", "").isalpha() and "ё" not in word[:1]:
                seen.add(word)
    return tuple(sorted(seen))


@functools.cache
def first_names(gender: str) -> tuple[str, ...]:
    g = "masc" if gender == "m" else "femn"
    out = []
    for w in lexicon("Name"):
        if any(g in p.tag and "Name" in p.tag and "nomn" in p.tag for p in morph().parse(w)):
            out.append(_cap(w))
    return tuple(out)


@functools.cache
def patronymic_pairs() -> tuple[tuple[str, str], ...]:
    """(мужское, женское) отчество, у которых в словаре есть обе формы."""
    pairs = []
    for w in lexicon("Patr"):
        ps = [p for p in morph().parse(w) if "Patr" in p.tag and "masc" in p.tag and "nomn" in p.tag]
        if not ps:
            continue
        f = ps[0].inflect({"femn", "nomn", "sing"})
        if f and f.word != w:
            pairs.append((_cap(w), _cap(f.word)))
    return tuple(pairs)


@functools.cache
def cities() -> tuple[dict, ...]:
    with (DATA / "city.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return tuple(r for r in rows if r["city"] and r["postal_code"])


@functools.cache
def street_types() -> tuple[tuple[str, str], ...]:
    """(сокращение, полное название) типов улиц уровня 7 ФИАС."""
    with (DATA / "socrbase.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["fias_level"] == "7"]
    keep = {"ул", "пер", "пр-кт", "ш", "наб", "б-р", "проезд", "пл", "мкр", "туп", "аллея", "линия", "тракт"}
    return tuple((r["name"], r["name_full"]) for r in rows if r["name"] in keep)


@functools.cache
def passport_issuers() -> tuple[tuple[str, str], ...]:
    with (DATA / "fms_unit.csv").open(encoding="utf-8") as f:
        return tuple((r["code"], r["name"]) for r in csv.DictReader(f) if r["code"] and r["name"])
