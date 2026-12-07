"""Двухпроходная сборка unmask: анализ падежей ФИО моделью → детерминированный текст.

Первый проход (в solve.py) — отдельный модельный вызов по analyst.md: для
каждого вхождения ФИО определяет требуемый падеж (nom/gen/dat/acc/instr/prep)
по окну контекста, хвосту, полу и меню шести форм. Второй проход — эта сборка:
не-ФИО значения берутся точно из mapping, каждое ФИО заменяется формой из
меню pymorphy3 для выбранного падежа; при невалидном или отсутствующем
анализе падеж выбирают детерминированные правила S05 (morph.py). Текст вне
меток всегда копируется из исходного reply символ в символ.
"""
from __future__ import annotations

from labels import canonical_map, find_labels, lookup
from morph import (
    CASE_CODES,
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

WINDOW = 6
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
    """Компактный список вхождений ФИО для отдельного модельного анализа падежей."""
    lines = []
    for info in infos:
        if info["forms"] is None:
            continue
        occ = info["occ"]
        tail = f'хвост «{occ["tail"]}»' if occ["tail"] else "без хвоста"
        gender = GENDER_RU.get(info["gender"], "не определён")
        menu = "; ".join(f"{code}: {form}" for code, _case, form in info["forms"])
        lines.append(
            f'{info["n"]}. {occ["surface"]} — канон «{info["value"]}», {tail}, '
            f'пол: {gender}; до: «{info["before"]}»; после: «{info["after"]}»; '
            f"формы: {menu}."
        )
    if not lines:
        return ""
    return ("Вхождения ФИО в порядке текста (номер = порядок всех меток "
            "в reply):\n" + "\n".join(lines))


def resolve_cases(reply: str, infos, analyst_cases: dict) -> None:
    """Падеж каждого ФИО: модельный анализ, при невалидном — детерминированный S05."""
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


def build_text(reply: str, infos) -> str:
    """Итог: не-ФИО точно из mapping, ФИО — форма выбранного падежа из меню."""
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


def deterministic_answer(reply: str, mapping: dict) -> str:
    """Запасной путь без модели: падежи по правилам S05, не-ФИО точно."""
    infos = occurrences_with_context(reply, mapping)
    resolve_cases(reply, infos, {})
    return build_text(reply, infos)
