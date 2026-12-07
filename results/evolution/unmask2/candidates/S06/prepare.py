"""Подготовка контекста для модельного режима runner (unmask).

stdin: {"input": "<JSON-строка задачи>", "assets_dir": ...}
stdout: {"context": "<подсказка>"}. Модель не вызывается.

Для каждого вхождения метки в порядке текста контекст даёт поверхность,
класс/номер, каноническое значение, хвост (у ФИО), 3–4 слова до и после, а
для ФИО — меню шести падежных форм, собранное pymorphy3 в names.py.
"""
import json
import re
import sys

from labels import canonical_map, find_labels, load_input, lookup
from names import name_menu

WINDOW = 4


def _window(reply: str, start: int, end: int) -> tuple[str, str]:
    before = re.findall(r"\S+", reply[:start])[-WINDOW:]
    after = re.findall(r"\S+", reply[end:])[:WINDOW]
    return " ".join(before), " ".join(after)


def build_context(reply: str, mapping: dict) -> str:
    occurrences = find_labels(reply)
    if not occurrences:
        return "Метки в reply не найдены; верни текст без изменений."
    canon = canonical_map(mapping)
    lines = [
        "Все метки reply в порядке текста. Для не-ФИО вставь значение из "
        "mapping точно, без склонения. Для ФИО выбери одну форму из меню "
        "шести падежей по управляющему слову, предлогу, согласованию и "
        "хвосту и вставь её дословно; хвост входит в метку и заменяется "
        "вместе с ней.",
    ]
    for n, occ in enumerate(occurrences, 1):
        value = lookup(canon, occ["cls"], occ["idx"])
        before, after = _window(reply, occ["start"], occ["end"])
        if occ["cls"] == "ФИО":
            tail = occ["tail"]
            tail_part = f", хвост «{tail}»" if tail else ""
            canonical = value if value is not None else "?"
            lines.append(
                f'{n}. {occ["surface"]} → ФИО[{occ["idx"]}], канон '
                f'«{canonical}»{tail_part}; до: «{before}»; после: «{after}»'
            )
            menu = name_menu(value, tail) if value is not None else ""
            if menu:
                lines.append("   " + menu)
            else:
                lines.append(
                    "   меню недоступно; поставь каноническую форму из mapping"
                    if value is not None
                    else "   значение не найдено; оставь метку как есть"
                )
        else:
            if value is not None:
                detail = (
                    f'{n}. {occ["surface"]} → {occ["cls"]}[{occ["idx"]}] = '
                    f'«{value}»; до: «{before}»; после: «{after}»; '
                    "подставить точно"
                )
            else:
                detail = (
                    f'{n}. {occ["surface"]} → {occ["cls"]}[{occ["idx"]}]; '
                    f'до: «{before}»; после: «{after}»; значение не найдено — '
                    "оставь метку как есть"
                )
            lines.append(detail)
    return "\n".join(lines)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        raw = payload.get("input")
        if not isinstance(raw, str):
            raise ValueError("input must be a string")
        task = load_input(raw)
        context = build_context(task["reply"], task.get("mapping") or {})
    except Exception:
        context = ""
    print(json.dumps({"context": context}, ensure_ascii=False))


if __name__ == "__main__":
    main()
