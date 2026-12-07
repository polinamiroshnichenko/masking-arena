"""Аудит разметки mask: ПДн вне спанов, мусор внутри спанов, дубликаты.

    uv run python tools/data_audit.py operator/data_v2/train.jsonl [--show 5]

Проверки вне спанов (эталон + нейтральная зона): номера с верной контрольной суммой (СНИЛС, ИНН 10/12,
карта по Луну), почты (в т.ч. «собака», [at]), телефоны +7/8 и 10 цифр, слова из словаря фамилий
(кроме известных эпонимов) — кандидаты в пропущенные ФИО. Внутри спанов: цифры в ФИО, ФИО без заглавных,
число цифр телефона, почта без @/собака/at, пустые и слишком длинные спаны.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "case" / "dataset"))
from generator import values as V  # noqa: E402

EMAIL_RE = re.compile(r"[\w.+-]+\s*(?:@|\[at\]|\(at\)| собака )\s*[\w-]+(?:\.|\s*\[dot\]\s*)[a-z]{2,}", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[\s(‑-]*\d{3}[\s)‑-]*\d{3}[\s‑-]*\d{2}[\s‑-]*\d{2}(?!\d)")
NUM_RE = re.compile(r"(?<![\d-])\d[\d \-]{8,22}\d(?![\d-])")


def inn_valid(s: str) -> bool:
    d = [int(c) for c in s]

    def ck(w: list[int], k: int) -> int:
        return sum(a * b for a, b in zip(w, d[:k], strict=False)) % 11 % 10
    if len(d) == 10:
        return ck([2, 4, 10, 3, 5, 9, 4, 6, 8], 9) == d[9]
    if len(d) == 12:
        return (ck([7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 10) == d[10]
                and ck([3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 11) == d[11])
    return False


def checksum_kind(digits: str) -> str | None:
    if len(digits) == 11 and V.snils_checksum(digits[:9]) == digits[9:] and digits[:9] > "001001998":
        return "СНИЛС"
    if len(digits) in (10, 12) and inn_valid(digits):
        return f"ИНН{len(digits)}"
    if len(digits) == 16 and V.luhn_valid(digits):
        return "КАРТА"
    return None


def audit(path: Path, show: int) -> dict:
    surnames = set()
    lex = ROOT / "external" / "datasets" / "derived" / "lexicon_v2.json"
    if lex.exists():
        surnames = {s for s in json.loads(lex.read_text(encoding="utf-8"))["surnames"] if len(s) >= 5}
    issues: dict[str, list[str]] = {}
    texts = Counter()
    n = 0

    def add(kind: str, ex_id: str, snippet: str) -> None:
        issues.setdefault(kind, []).append(f"{ex_id}: {snippet!r}")

    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        inp, ref = json.loads(r["input"]), json.loads(r["reference"])
        if inp["task"] != "mask":
            continue
        n += 1
        text = inp["text"]
        texts[text] += 1
        covered = [False] * len(text)
        for s in ref["spans"] + ref.get("ignore", []):
            for i in range(s["start"], s["end"]):
                covered[i] = True

        def outside(a: int, b: int, covered: list[bool] = covered) -> bool:
            return not any(covered[a:b])

        for m in NUM_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            kind = checksum_kind(digits)
            if kind and outside(*m.span()):
                add(f"вне спанов: номер проходит контрольную сумму {kind}", r["id"],
                    text[max(0, m.start() - 25):m.end()])
        for m in EMAIL_RE.finditer(text):
            if outside(*m.span()):
                add("вне спанов: почта", r["id"], m.group())
        for m in PHONE_RE.finditer(text):
            if outside(*m.span()):
                add("вне спанов: телефон", r["id"], text[max(0, m.start() - 20):m.end()])
        for m in re.finditer(r"\b[А-ЯЁ][а-яё]{4,}\b", text):
            if m.group() in surnames and outside(*m.span()):
                add("вне спанов: слово из словаря фамилий", r["id"], text[max(0, m.start() - 30):m.end() + 15])
        for s in ref["spans"]:
            v = text[s["start"]:s["end"]]
            lbl = s["label"]
            if not v.strip() or len(v) > 160:
                add(f"спан {lbl}: пустой или длинный", r["id"], v[:80])
            if lbl == "ФИО" and (re.search(r"\d", v) or not re.search(r"[A-ZА-ЯЁ]", v) and not text.islower()):
                add("спан ФИО: цифры или нет заглавных", r["id"], v)
            if lbl == "ТЕЛЕФОН" and re.search(r"\d", v) and not 10 <= len(re.sub(r"\D", "", v)) <= 15:
                add("спан ТЕЛЕФОН: число цифр", r["id"], v)
            if lbl == "EMAIL" and not re.search(r"@|\bat\b|собака", v, re.I):
                add("спан EMAIL: нет @", r["id"], v)
            if v != v.strip():
                add(f"спан {lbl}: пробел на краю", r["id"], v)
    dup = sum(c - 1 for c in texts.values() if c > 1)
    report = {"file": str(path), "docs": n, "duplicate_docs": dup,
              "issues": {k: len(v) for k, v in sorted(issues.items())}}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    for k, v in sorted(issues.items()):
        print(f"\n## {k} ({len(v)})")
        for x in v[:show]:
            print("  ", x)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, nargs="+")
    p.add_argument("--show", type=int, default=5)
    a = p.parse_args()
    for d in a.data:
        audit(d, a.show)


if __name__ == "__main__":
    main()
