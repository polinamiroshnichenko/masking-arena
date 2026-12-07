"""Устойчивый разбор ответа модели.

Ожидается JSON-массив {"text": "<точная подстрока>", "label": "<класс>"}.
Поддерживаются: голый массив, массив в ```-блоке, массив внутри пояснений,
объект с массивом под одним из типовых ключей, один объект-элемент, а также
спасение отдельных объектов из обрезанного/битого JSON. Полный разбор означает,
что корректный ответ получен и повтор не нужен.
"""
from __future__ import annotations

import json
import re

LABELS = (
    "ФИО", "АДРЕС", "ТЕЛЕФОН", "EMAIL", "ПАСПОРТ",
    "СНИЛС", "ИНН", "КАРТА", "СЧЕТ", "ДАТА_РОЖДЕНИЯ",
)

_TEXT_KEYS = ("text", "value", "span", "original", "fragment", "substring", "match", "surface")
_LABEL_KEYS = ("label", "type", "class", "entity", "category", "tag", "pii_type")
_ARRAY_KEYS = (
    "spans", "items", "entities", "results", "data",
    "pii", "fragments", "objects", "matches", "array",
)

_LABEL_ALIASES = {
    "ФИО": "ФИО", "ФИО_ЧЕЛОВЕКА": "ФИО", "ИМЯ": "ФИО",
    "ФАМИЛИЯ": "ФИО", "ПЕРСОНА": "ФИО",
    "АДРЕС": "АДРЕС", "АДРЕС_ДОСТАВКИ": "АДРЕС",
    "АДРЕС_РЕГИСТРАЦИИ": "АДРЕС", "ПОЧТОВЫЙ_АДРЕС": "АДРЕС",
    "ТЕЛЕФОН": "ТЕЛЕФОН", "ТЕЛ": "ТЕЛЕФОН",
    "НОМЕР_ТЕЛЕФОНА": "ТЕЛЕФОН", "ТЕЛЕФОННЫЙ_НОМЕР": "ТЕЛЕФОН",
    "EMAIL": "EMAIL", "E_MAIL": "EMAIL", "ПОЧТА": "EMAIL",
    "ЭЛЕКТРОННАЯ_ПОЧТА": "EMAIL", "E-MAIL": "EMAIL",
    "ПАСПОРТ": "ПАСПОРТ", "ПАСПОРТНЫЕ_ДАННЫЕ": "ПАСПОРТ",
    "СЕРИЯ_И_НОМЕР_ПАСПОРТА": "ПАСПОРТ",
    "ИНН": "ИНН", "ИНН_ФИЗЛИЦА": "ИНН",
    "СНИЛС": "СНИЛС",
    "КАРТА": "КАРТА", "БАНКОВСКАЯ_КАРТА": "КАРТА", "НОМЕР_КАРТЫ": "КАРТА",
    "СЧЕТ": "СЧЕТ", "СЧЁТ": "СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ": "СЧЕТ",
    "БАНКОВСКИЙ_СЧЕТ": "СЧЕТ", "НОМЕР_СЧЕТА": "СЧЕТ",
    "ДАТА_РОЖДЕНИЯ": "ДАТА_РОЖДЕНИЯ", "ДАТАРОЖДЕНИЯ": "ДАТА_РОЖДЕНИЯ",
    "ДР": "ДАТА_РОЖДЕНИЯ", "ДЕНЬ_РОЖДЕНИЯ": "ДАТА_РОЖДЕНИЯ",
    "ДАТА_РОЖДЕНИЯ_ЧЕЛОВЕКА": "ДАТА_РОЖДЕНИЯ",
}


def normalize_label(raw) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().upper().replace("Ё", "Е")
    key = re.sub(r"[\s\-]+", "_", key).strip("_")
    if key in LABELS:
        return key
    return _LABEL_ALIASES.get(key)


def _pick(item: dict, keys: tuple[str, ...]):
    lowered = {str(k).strip().lower(): v for k, v in item.items()}
    for key in keys:
        if key in lowered:
            return lowered[key]
    return None


def _item_dict(raw: dict) -> dict | None:
    text = _pick(raw, _TEXT_KEYS)
    label = normalize_label(_pick(raw, _LABEL_KEYS))
    if not isinstance(text, str) or not text.strip() or label is None:
        return None
    return {"text": text, "label": label}


def _normalize(data) -> tuple[list[dict], bool]:
    """Вернуть (элементы, структурно_валидно). Пустой список — валидный ответ «ПДн нет»."""
    if isinstance(data, list):
        items: list[dict] = []
        ok = True
        for raw in data:
            if isinstance(raw, dict):
                item = _item_dict(raw)
                if item:
                    items.append(item)
                else:
                    ok = False
            else:
                ok = False
        if not data:
            return [], True
        return items, bool(items) and ok
    if isinstance(data, dict):
        item = _item_dict(data)
        if item:
            return [item], True
        for key in _ARRAY_KEYS:
            if key in data:
                return _normalize(data[key])
        return [], False
    return [], False


def _dedupe(items: list[dict]) -> list[dict]:
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for item in items:
        key = (item["text"], item["label"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _strip_fences(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _balanced_region(content: str, start: int) -> str | None:
    """Сбалансированный фрагмент от content[start] (скобка '[' или '{')."""
    opener = content[start]
    closer = "]" if opener == "[" else "}"
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(content)):
        ch = content[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return content[start:i + 1]
    return None


def _salvage_objects(content: str) -> list[dict]:
    decoder = json.JSONDecoder()
    items: list[dict] = []
    pos = content.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(content[pos:])
        except json.JSONDecodeError:
            pos = content.find("{", pos + 1)
            continue
        if isinstance(obj, dict):
            item = _item_dict(obj)
            if item:
                items.append(item)
        pos = content.find("{", pos + end)
    return _dedupe(items)


def _has_unmatched(content: str, opener: str) -> bool:
    pos = content.find(opener)
    while pos != -1:
        if _balanced_region(content, pos) is None:
            return True
        pos = content.find(opener, pos + 1)
    return False


def parse_content(content: str) -> tuple[list[dict], bool]:
    """Разобрать ответ модели. complete=True — получен полный корректный JSON."""
    if not isinstance(content, str) or not content.strip():
        return [], False
    candidates = [content]
    fenced = _strip_fences(content)
    if fenced != content:
        candidates.append(fenced)
    invalid_full_json: set[int] = set()
    for index, candidate in enumerate(candidates):
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        items, ok = _normalize(data)
        if ok:
            return items, True
        # Полный JSON разобран, но структурно невалиден (например, в массиве есть
        # элемент без text/label). Это техническая ошибка: повтор, не «лучший» срез.
        invalid_full_json.add(index)
    for index, candidate in enumerate(candidates):
        if index in invalid_full_json:
            continue
        for opener in ("[", "{"):
            pos = candidate.find(opener)
            while pos != -1:
                region = _balanced_region(candidate, pos)
                if region is not None:
                    try:
                        data = json.loads(region)
                    except (json.JSONDecodeError, TypeError):
                        data = None
                    if data is not None:
                        items, ok = _normalize(data)
                        # Одиночный объект из обрезанного массива не считаем полным
                        # ответом: иначе потеряется повтор и часть сущностей.
                        if ok and not (opener == "{" and _has_unmatched(candidate, "[")):
                            return items, True
                pos = candidate.find(opener, pos + 1)
    return _salvage_objects(fenced), False
