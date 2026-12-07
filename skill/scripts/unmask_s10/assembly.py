"""Детерминированная сборка ответа S10 из reply, mapping и выбора модели по ФИО.

Текст вне меток копируется из исходного reply символ в символ; не-ФИО
значения берутся точно из mapping. Для ФИО принимается только дословная
форма из меню шести падежей (с точностью до пробелов и ё/е). Если модель
испортила форму при копировании (пропущен финальный знак инициалов или
изменены буквы основы), падеж восстанавливается по хвосту, тегам pymorphy3
и близости к пунктам меню и подставляется точная форма меню. Если модель
оставила именительный падеж, а детерминированные правила S05 дают косвенный
падеж по сильной подсказке (предлог, управляющий глагол, согласование;
хвост допускает падеж), подставляется точная форма меню этого падежа.
Невалидный ответ модели или неразбираемый текст целиком отдают сборку
детерминированному fallback S05.
"""
from __future__ import annotations

import json
from difflib import SequenceMatcher

import names
from labels import (
    _norm,
    align_values,
    canonical_map,
    find_labels,
    gap_ok,
    lookup,
    split_segments,
)
from morph import CASES, context_words, score_case, sentence_bounds
from pipeline import deterministic_answer

CASE_GRAM = dict(names.CASES)
CASE_ORDER = [code for code, _case in names.CASES]
STRONG_SCORE = 3.0
STRONG_MARGIN = 1.0


def _case_index(code: str) -> int:
    return CASE_ORDER.index(code) if code in CASE_ORDER else len(CASE_ORDER)


def _exact_codes(text: str, forms: dict[str, str]) -> list[str]:
    key = _norm(text)
    codes = [code for code, form in forms.items() if _norm(form) == key]
    return sorted(codes, key=_case_index)


def _is_initial(token: str) -> bool:
    return bool(names._INITIAL.fullmatch(token))


def _case_evidence(gap_tokens: list[str], gram: str) -> float:
    """Средняя опора pymorphy3 на падеж по не-инициалам (0..1)."""
    values: list[float] = []
    for token in gap_tokens:
        if _is_initial(token):
            continue
        best = 0.0
        for parse in names._parses(token):
            case = getattr(parse.tag, "case", None)
            if case is not None and str(case) == gram:
                best = max(best, parse.score)
        values.append(best)
    if not values:
        return 0.0
    return sum(values) / len(values)


def _infer_corrupted_case(gap: str, value: str, forms: dict[str, str],
                          allowed: list[str] | None) -> str | None:
    """Предполагаемый падеж испорченной формы по хвосту, тегам и меню."""
    tokens = gap.split()
    if not tokens:
        return None
    if any(len(form.split()) != len(tokens) for form in forms.values()):
        return None
    surname = names.surname_position(value)
    if surname is None or surname >= len(tokens):
        return None
    candidates = [code for code in CASE_ORDER if code in forms]
    if allowed is not None:
        candidates = [code for code in candidates if code in allowed]
    if not candidates:
        return None
    scored: list[tuple[float, int, str]] = []
    for code in candidates:
        form_tokens = forms[code].split()
        sims = [
            SequenceMatcher(None, _norm(left).lower(), _norm(right).lower()).ratio()
            for left, right in zip(tokens, form_tokens, strict=False)
        ]
        if sims[surname] < 0.80 or min(sims) < 0.70:
            continue
        similarity = sum(sims) / len(sims)
        evidence = _case_evidence(tokens, CASE_GRAM[code])
        scored.append((2.0 * similarity + 0.5 * evidence, _case_index(code), code))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score = scored[0][0]
    second = scored[1][0] if len(scored) >= 2 else 0.0
    if best_score < 1.80 or best_score - second < 0.12:
        return None
    return scored[0][2]


def _strong_case(reply: str, occ: dict, value: str, skip,
                 forms: dict[str, str]) -> str | None:
    """Косвенный падеж S05 только при сильной и однозначной подсказке."""
    tail_allowed = names.tail_cases(value, occ["tail"])
    if occ["tail"] and not tail_allowed:
        return None
    candidates = [code for code in CASE_ORDER
                  if code in forms and (tail_allowed is None or code in tail_allowed)]
    if not candidates:
        return None
    start, end = occ["start"], occ["end"]
    sent_s, sent_e = sentence_bounds(reply, start, end)
    left = context_words(reply, sent_s, start, skip)
    right = context_words(reply, end, sent_e, skip)
    scores = score_case(left, right, reply, start)
    top = max(candidates, key=lambda code: (scores[CASE_GRAM[code]], -_case_index(code)))
    if top == "nom":
        return None
    top_score = scores[CASE_GRAM[top]]
    others = [scores[gram] for gram in CASES if gram != CASE_GRAM[top]]
    second = max(others) if others else 0.0
    if top_score < STRONG_SCORE or top_score - second < STRONG_MARGIN:
        return None
    return top


def choose_fio(reply: str, occ: dict, gap: str | None, value: str, forms,
               skip) -> str:
    """Форма ФИО: точное меню, ремонт испорченной/именительной, иначе канон."""
    canonical = value
    if not forms:
        return canonical
    text = (gap or "").strip()
    if not text or not gap_ok(text, occ["surface"], canonical):
        case = _strong_case(reply, occ, canonical, skip, forms)
        return forms[case] if case is not None else canonical
    if _norm(text) == _norm(canonical):
        case = _strong_case(reply, occ, canonical, skip, forms)
        return forms[case] if case is not None else canonical
    codes = _exact_codes(text, forms)
    if codes:
        return forms[codes[0]]
    if not text.endswith("."):
        codes = _exact_codes(text + ".", forms)
        if codes:
            return forms[codes[0]]
    allowed = names.tail_cases(canonical, occ["tail"])
    code = None
    if not (occ["tail"] and not allowed):
        code = _infer_corrupted_case(text, canonical, forms, allowed)
    if code is not None:
        return forms[code]
    case = _strong_case(reply, occ, canonical, skip, forms)
    return forms[case] if case is not None else canonical


def build_answer(task: dict, model_text: str | None) -> str:
    """Собирает итог; вне меток — строго reply, не-ФИО — строго mapping."""
    reply = task["reply"]
    mapping = task.get("mapping") or {}
    if model_text is None:
        return deterministic_answer(reply, mapping)
    canon = canonical_map(mapping)
    occurrences = find_labels(reply)
    if not occurrences:
        return deterministic_answer(reply, mapping)
    segments = split_segments(reply, occurrences)
    gaps = align_values(model_text, segments, occurrences, canon)
    if gaps is None:
        return deterministic_answer(reply, mapping)
    skip = [(occ["start"], occ["end"]) for occ in occurrences]
    values: list[str | None] = [None] * len(occurrences)
    for i, occ in enumerate(occurrences):
        value = lookup(canon, occ["cls"], occ["idx"])
        if occ["cls"] != "ФИО" or value is None:
            values[i] = value
            continue
        forms = names.name_forms(value)
        values[i] = choose_fio(reply, occ, gaps[i], value, forms, skip)
    for i, occ in enumerate(occurrences):
        if values[i] is None:
            values[i] = occ["surface"]
    out, pos = [], 0
    for i, occ in enumerate(occurrences):
        out.append(reply[pos:occ["start"]])
        out.append(values[i])
        pos = occ["end"]
    out.append(reply[pos:])
    return json.dumps({"text": "".join(out)}, ensure_ascii=False)
