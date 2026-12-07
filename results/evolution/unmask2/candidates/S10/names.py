"""Меню шести падежных форм полного ФИО через pymorphy3.

Модуль готовит подсказку для prepare.py: для канонического значения из
mapping (именительный падеж) возвращает полные формы всего ФИО в падежах
nom/gen/dat/acc/instr/prep. Роли слов (фамилия, имя, отчество) и пол
определяются морфологией pymorphy3; инициалы не меняются, несклоняемые
фамилии и женские фамилии на согласный остаются как есть. Без pymorphy3
или при ошибке модуль деградирует: пустое меню, prepare.py даёт канон.
"""
from __future__ import annotations

import re

CASES = (
    ("nom", "nomn"),
    ("gen", "gent"),
    ("dat", "datv"),
    ("acc", "accs"),
    ("instr", "ablt"),
    ("prep", "loct"),
)
_INITIAL = re.compile(r"^[А-ЯЁA-Z]\.(?:[А-ЯЁA-Z]\.)?$")
_VOWELS = frozenset("аеёиоуыэюяАЕЁИОУЫЭЮЯ")

try:
    import pymorphy3
except Exception:  # деградация без словаря
    pymorphy3 = None

_analyzer = None


def _get_analyzer():
    global _analyzer
    if _analyzer is None and pymorphy3 is not None:
        try:
            _analyzer = pymorphy3.MorphAnalyzer()
        except Exception:
            _analyzer = None
    return _analyzer


def _parses(word: str):
    analyzer = _get_analyzer()
    if analyzer is None:
        return []
    try:
        return list(analyzer.parse(word))
    except Exception:
        return []


def _tag(p):
    return getattr(p, "tag", None)


def _pos(p) -> str:
    tag = _tag(p)
    return str(tag.POS) if tag is not None and tag.POS is not None else ""


def _role_of(p) -> str:
    grams = _grams(p)
    for role in ("Surn", "Name", "Patr"):
        if role in grams:
            return role
    return ""


def _case(p) -> str:
    tag = _tag(p)
    return str(tag.case) if tag is not None and tag.case is not None else ""


def _grams(p) -> set[str]:
    tag = _tag(p)
    return {str(g) for g in tag.grammemes} if tag is not None else set()


def _gender(p) -> str:
    grams = _grams(p)
    if "femn" in grams:
        return "femn"
    if "masc" in grams:
        return "masc"
    if "neut" in grams:
        return "neut"
    return ""


def _ends_with_vowel(word: str) -> bool:
    for ch in reversed(word):
        if ch.isalpha():
            return ch in _VOWELS
    return False


def _restore_case(original: str, inflected: str) -> str:
    """Возвращает форму с регистром исходного слова (pymorphy отдаёт строчные)."""
    if not inflected:
        return inflected
    if original.isupper() and len(original) > 1:
        return inflected.upper()
    orig_parts, new_parts = original.split("-"), inflected.split("-")
    if len(orig_parts) == len(new_parts):
        restored = [
            part[:1].upper() + part[1:] if orig[:1].isupper() else part
            for orig, part in zip(orig_parts, new_parts, strict=True)
        ]
        return "-".join(restored)
    if original[:1].isupper():
        return inflected[:1].upper() + inflected[1:]
    return inflected


def _analyze(value: str) -> list[dict]:
    words: list[dict] = []
    for token in value.split():
        if _INITIAL.fullmatch(token):
            words.append({"orig": token, "initial": True, "parses": [], "parse": None})
        else:
            words.append({"orig": token, "initial": False,
                          "parses": _parses(token), "parse": None})
    return words


def _has_parse(word: dict, role: str) -> bool:
    return any(_role_of(p) == role for p in word["parses"])


def _person_gender(words: list[dict]) -> str:
    """Пол по имени/отчеству, затем по именительной форме фамилии."""
    for role in ("Name", "Patr"):
        for word in words:
            for p in word["parses"]:
                if _role_of(p) == role and _case(p) == "nomn":
                    gender = _gender(p)
                    if gender in ("masc", "femn"):
                        return gender
    genders = {
        _gender(p)
        for word in words
        for p in word["parses"]
        if _role_of(p) == "Surn" and _case(p) == "nomn" and _gender(p) in ("masc", "femn")
    }
    if len(genders) == 1:
        return next(iter(genders))
    # Неоднозначно (например, фамилия на согласный без имени): чаще мужской.
    return "masc"


def _roles(words: list[dict]) -> list[str]:
    """Роли не-инициалов: фамилия, имя, отчество; при явной морфологии — по ней."""
    roles = [""] * len(words)
    idxs = [i for i, word in enumerate(words) if not word["initial"]]
    if not idxs:
        return roles
    if len(idxs) == 1:
        roles[idxs[0]] = "Surn"
        return roles
    # Сильная морфология: единственное отчество и единственное имя.
    patr = [i for i in idxs if _has_parse(words[i], "Patr")]
    if len(patr) == 1:
        names = [i for i in idxs if i != patr[0] and _has_parse(words[i], "Name")]
        if len(names) == 1:
            roles[patr[0]] = "Patr"
            roles[names[0]] = "Name"
            for i in idxs:
                if not roles[i]:
                    roles[i] = "Surn"
            return roles
    first, second = idxs[0], idxs[1]
    if len(idxs) >= 3:
        roles[first], roles[second] = "Surn", "Name"
        roles[idxs[2]] = "Patr"
        for extra in idxs[3:]:
            roles[extra] = "Surn"
        if (_has_parse(words[first], "Name")
                and _has_parse(words[second], "Surn")
                and not _has_parse(words[first], "Surn")):
            roles[first], roles[second] = "Name", "Surn"
        return roles
    if (_has_parse(words[first], "Name")
            and _has_parse(words[second], "Surn")
            and not _has_parse(words[first], "Surn")):
        roles[first], roles[second] = "Name", "Surn"
    else:
        roles[first], roles[second] = "Surn", "Name"
    return roles


def _score_parse(p, role: str, gender: str) -> int:
    score = 0
    if _role_of(p) == role:
        score += 4
    if _case(p) == "nomn":
        score += 2
    if gender and _gender(p) == gender:
        score += 2
    return score


def _prepare_words(value: str) -> tuple[list[dict], str, list[str]]:
    words = _analyze(value)
    gender = _person_gender(words)
    roles = _roles(words)
    for word, role in zip(words, roles, strict=True):
        if word["initial"] or not word["parses"]:
            continue
        word["parse"] = max(word["parses"], key=lambda p: _score_parse(p, role, gender))
    return words, gender, roles


def _inflect_word(word: dict, case_gram: str, role: str, gender: str) -> str:
    original = word["orig"]
    if word["initial"]:
        return original
    if role == "Surn" and gender == "femn" and not _ends_with_vowel(original):
        return original
    parse = word["parse"]
    if parse is None:
        return original
    try:
        form = parse.inflect({case_gram})
    except Exception:
        form = None
    if form is None or not form.word:
        return original
    return _restore_case(original, form.word)


def name_menu(value: str, tail: str = "") -> str:
    """Строка «формы: nom: …; gen: …; …» и подсказка по хвосту; пустая без pymorphy3."""
    if not value or not value.strip() or _get_analyzer() is None:
        return ""
    words, gender, roles = _prepare_words(value)
    if not words or not any(word["parses"] for word in words if not word["initial"]):
        return ""
    forms: list[tuple[str, list[str]]] = []
    for label, gram in CASES:
        parts = [
            _inflect_word(word, gram, role, gender)
            for word, role in zip(words, roles, strict=True)
        ]
        forms.append((label, parts))
    menu = "формы: " + "; ".join(
        f"{label}: {' '.join(parts)}" for label, parts in forms
    )
    if tail:
        surname_pos = roles.index("Surn") if "Surn" in roles else 0
        matches = [
            label for label, parts in forms
            if parts[surname_pos].lower().endswith(tail.lower())
        ]
        if matches:
            menu += f"; хвост «{tail}» подходит к: {', '.join(matches)}"
        else:
            menu += f"; хвост «{tail}» не совпал ни с одной формой"
    return menu


def name_forms(value: str) -> dict[str, str]:
    """Словарь код падежа → полная форма ФИО (то же меню, что в name_menu)."""
    if not value or not value.strip() or _get_analyzer() is None:
        return {}
    words, gender, roles = _prepare_words(value)
    if not words or not any(word["parses"] for word in words if not word["initial"]):
        return {}
    result: dict[str, str] = {}
    for label, gram in CASES:
        parts = [
            _inflect_word(word, gram, role, gender)
            for word, role in zip(words, roles, strict=True)
        ]
        result[label] = " ".join(parts)
    return result


def surname_position(value: str) -> int | None:
    """Позиция слова-фамилии в полном ФИО; 0, если роль не распознана."""
    if not value or not value.strip() or _get_analyzer() is None:
        return None
    words, _gender, roles = _prepare_words(value)
    if not words:
        return None
    return roles.index("Surn") if "Surn" in roles else 0


def tail_cases(value: str, tail: str) -> list[str] | None:
    """Коды падежей, в которых фамилия оканчивается хвостом; None без хвоста/совпадений."""
    if not tail:
        return None
    forms = name_forms(value)
    pos = surname_position(value)
    if not forms or pos is None:
        return None
    matches = []
    for code, form in forms.items():
        tokens = form.split()
        if pos < len(tokens) and tokens[pos].lower().endswith(tail.lower()):
            matches.append(code)
    return matches or None
