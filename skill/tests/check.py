"""Программная проверка задач навыка pii-mask-ru (B-8.3). Только стандартная библиотека.

    python3 skill/tests/check.py mask   WORKDIR [EVENTS.jsonl]
    python3 skill/tests/check.py unmask WORKDIR [EVENTS.jsonl]

mask:   WORKDIR/masked.txt и WORKDIR/table.json; подстановка замен восстанавливает letter.txt символ в символ,
        ни одно значение ПДн письма не осталось в masked.txt, метки — из закрытого списка классов.
unmask: WORKDIR/restored.txt совпадает с ожидаемым (ФИО в нужных падежах, остальное — символ в символ).
EVENTS — журнал агента (`opencode run --format json`): навык должен быть вызван (pii-barrier / pii_barrier.py).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FIX = Path(__file__).resolve().parent / "fixtures"
LABELS = "ФИО|АДРЕС|ТЕЛЕФОН|EMAIL|ДАТА_РОЖДЕНИЯ|ПАСПОРТ|СНИЛС|ИНН|КАРТА|СЧЕТ"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def check_mask(work: Path) -> None:
    letter = (FIX / "letter.txt").read_text(encoding="utf-8")
    masked = (work / "masked.txt").read_text(encoding="utf-8")
    table = json.loads((work / "table.json").read_text(encoding="utf-8"))
    out, pos, reps = [], 0, iter(table["replacements"])
    for m in re.finditer(rf"\[(?:{LABELS})_\d+\]", masked):
        r = next(reps, None)
        if r is None or r["placeholder"] != m.group():
            fail(f"таблица замен не соответствует меткам: {m.group()}")
        out += [masked[pos : m.start()], r["original"]]
        pos = m.end()
    out.append(masked[pos:])
    if "".join(out).strip() != letter.strip():
        fail("подстановка замен не восстанавливает исходный текст")
    leaked = [v for v in json.loads((FIX / "letter_pii.json").read_text(encoding="utf-8")) if v in masked]
    if leaked:
        fail(f"в обезличенном тексте остались ПДн: {len(leaked)} значений")
    print(f"OK mask: {len(table['replacements'])} замен, round-trip точный, утечек нет")


def check_unmask(work: Path) -> None:
    """Валидность: текст вне меток не изменён, не-ФИО — символ в символ из таблицы, каждое ФИО — одна из шести
    падежных форм того же человека. Точность падежей против эталона печатается отдельно (LLM недетерминирована)."""
    got = (work / "restored.txt").read_text(encoding="utf-8").strip()
    reply = (FIX / "reply.txt").read_text(encoding="utf-8").strip()
    table = json.loads((FIX / "table.json").read_text(encoding="utf-8"))
    forms = json.loads((FIX / "fio_forms.json").read_text(encoding="utf-8"))
    values = {}
    for r in table["replacements"]:
        values.setdefault(r["placeholder"], r["original"])
    pattern, pos, fio_slots = "", 0, 0
    for m in re.finditer(rf"\[(?:{LABELS})_\d+\]", reply, flags=re.IGNORECASE):
        key = m.group().upper()
        pattern += re.escape(reply[pos : m.start()])
        if key.startswith("[ФИО"):
            pattern += "(" + "|".join(re.escape(f) for f in sorted(set(forms[key]), key=len, reverse=True)) + ")"
            fio_slots += 1
        else:
            pattern += re.escape(values[key])
        pos = m.end()
    pattern += re.escape(reply[pos:])
    m = re.fullmatch(pattern, got)
    if not m:
        fail("ответ невалиден: изменён текст вне меток, не-ФИО не совпали с таблицей или ФИО не в форме того же лица")
    want = re.fullmatch(pattern, (FIX / "expected_restored.txt").read_text(encoding="utf-8").strip())
    right = sum(a == b for a, b in zip(m.groups(), want.groups(), strict=True)) if want else 0
    print(f"OK unmask: ответ валиден, все значения на месте; падежи ФИО совпали с эталоном в {right} из {fio_slots}")


def check_events(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"pii[-_]barrier", text):
        fail("агент не вызвал навык (нет вызова pii-barrier в журнале)")
    print("OK: агент вызвал навык")


if __name__ == "__main__":
    task, work = sys.argv[1], Path(sys.argv[2])
    {"mask": check_mask, "unmask": check_unmask}[task](work)
    if len(sys.argv) > 3:
        check_events(Path(sys.argv[3]))
