"""Сборка аннотации вхождений, черновика и контекста для llm-analyzer.

Модуль общий для prepare.py (модельный режим) и solve.py (детерминированный
запасной режим). Черновик заменяет все метки: не-ФИО — точным значением из
mapping, места ФИО — маркерами `{{ФИО_n}}`; текст вне меток не меняется.
"""
from __future__ import annotations

from labels import canonical_map, find_labels, lookup
from morph import (
    CASE_NAMES_RU,
    CASE_SHORT,
    context_words,
    gender_hint_of,
    gender_of_parsed,
    menu_forms,
    parse_fio,
    resolve_case_checked,
    sentence_bounds,
)

WINDOW = 4
GENDER_RU = {"masc": "мужской", "femn": "женский"}


def _marker(n: int) -> str:
    return "{{ФИО_%d}}" % n


def occurrences_with_context(reply: str, mapping: dict):
    """Вхождения в тексте с окном, каноном, полом и меню форм для ФИО."""
    occurrences = find_labels(reply)
    canon = canonical_map(mapping)
    skip = [(occ["start"], occ["end"]) for occ in occurrences]
    infos = []
    for n, occ in enumerate(occurrences, 1):
        value = lookup(canon, occ["cls"], occ["idx"])
        sent_s, sent_e = sentence_bounds(reply, occ["start"], occ["end"])
        left = context_words(reply, sent_s, occ["start"], skip)
        right = context_words(reply, occ["end"], sent_e, skip)
        info = {
            "n": n,
            "occ": occ,
            "value": value,
            "before": " ".join(w for _, _, w in left[-WINDOW:]),
            "after": " ".join(w for _, _, w in right[:WINDOW]),
            "left": left,
            "right": right,
            "case": None,
            "forms": None,
            "gender": None,
        }
        if occ["cls"] == "ФИО" and value is not None:
            hint = gender_hint_of(left, right)
            info["gender"] = gender_of_parsed(parse_fio(value), hint)
            info["forms"] = menu_forms(value, hint)
        infos.append(info)
    return infos


def analysis_hints(infos) -> str:
    """Компактный список вхождений ФИО для отдельного модельного анализа."""
    lines = []
    for info in infos:
        if info["forms"] is None:
            continue
        occ = info["occ"]
        tail = f'хвост «{occ["tail"]}»' if occ["tail"] else "без хвоста"
        gender = GENDER_RU.get(info["gender"], "не определён")
        lines.append(
            f'{info["n"]}. {occ["surface"]} — канон «{info["value"]}», {tail}, '
            f'пол: {gender}; до: «{info["before"]}»; после: «{info["after"]}»'
        )
    if not lines:
        return ""
    return ("Вхождения ФИО в порядке текста (номер = порядок всех меток "
            "в reply):\n" + "\n".join(lines))


def resolve_cases(reply: str, infos, analyst_cases: dict) -> None:
    """Падеж каждого ФИО: модельный, при пропуске или конфликте — запасной."""
    skip = [(info["occ"]["start"], info["occ"]["end"]) for info in infos]
    prev_case = None
    prev_end = -1
    for info in infos:
        if info["forms"] is None:
            prev_case = None
            continue
        occ = info["occ"]
        case, _hint = resolve_case_checked(
            reply,
            (occ["start"], occ["end"]),
            info["value"],
            skip,
            prev_case,
            prev_end,
            occ["tail"],
            analyst_cases.get(info["n"]),
        )
        info["case"] = case
        prev_case = case
        prev_end = occ["end"]


def build_draft(reply: str, infos) -> str:
    out, pos = [], 0
    for info in infos:
        occ = info["occ"]
        out.append(reply[pos:occ["start"]])
        if info["forms"] is not None:
            out.append(_marker(info["n"]))
        elif info["value"] is not None:
            out.append(info["value"])
        else:
            out.append(occ["surface"])
        pos = occ["end"]
    out.append(reply[pos:])
    return "".join(out)


def build_context(reply: str, infos) -> str:
    draft = build_draft(reply, infos)
    lines = [
        "Черновик итогового текста: все метки уже заменены, а места ФИО "
        "обозначены маркерами вида {{ФИО_n}}. Замени каждый маркер на форму "
        "из его меню по указанному падежу; больше ничего в черновике не меняй.",
        "",
        draft,
        "",
    ]
    if not infos:
        lines.append("Вхождений меток не найдено: верни черновик без изменений.")
        return "\n".join(lines)
    lines.append("Вхождения в порядке текста:")
    for info in infos:
        occ = info["occ"]
        if info["forms"] is None:
            if info["value"] is not None:
                lines.append(
                    f'{info["n"]}. {occ["surface"]} — {occ["cls"]}[{occ["idx"]}]; '
                    f'значение «{info["value"]}» уже стоит в черновике; не меняй.'
                )
            else:
                lines.append(
                    f'{info["n"]}. {occ["surface"]} — {occ["cls"]}[{occ["idx"]}]; '
                    "значения в mapping нет, в черновике метка оставлена как есть."
                )
            continue
        tail = f'хвост «{occ["tail"]}»' if occ["tail"] else "хвоста нет"
        gender = GENDER_RU.get(info["gender"], "не определён")
        case = info["case"]
        lines.append(
            f'{info["n"]}. {occ["surface"]} — ФИО[{occ["idx"]}], в черновике '
            + _marker(info["n"])
            + f', канон «{info["value"]}», {tail}, пол: {gender}; '
            f'требуемый падеж: {CASE_NAMES_RU[case]} (код {CASE_SHORT[case]}); '
            f'до: «{info["before"]}»; после: «{info["after"]}».'
        )
        menu = "; ".join(
            f"{code}: {form}" for code, _case, form in info["forms"]
        )
        lines.append("   формы: " + menu + ".")
    return "\n".join(lines)


def build_deterministic_text(reply: str, infos) -> str:
    """Итог без модели: не-ФИО точно, ФИО — форма выбранного падежа."""
    out, pos = [], 0
    for info in infos:
        occ = info["occ"]
        out.append(reply[pos:occ["start"]])
        if info["forms"] is not None and info["case"] is not None:
            forms = {code: form for code, _case, form in info["forms"]}
            out.append(forms[CASE_SHORT[info["case"]]])
        elif info["value"] is not None:
            out.append(info["value"])
        else:
            out.append(occ["surface"])
        pos = occ["end"]
    out.append(reply[pos:])
    return "".join(out)
