"""menu-choice: модель выбирает формы ФИО из меню шести падежей.

stdin: {"input": "<JSON-строка>", "assets_dir": ..., [parameters, model,
        model_base_url, model_request_timeout]}.
stdout: {"answer": "<JSON-строка {\"text\": ...}>"}.

Механизм: solve.py сам находит все вхождения меток в reply, для каждого ФИО
строит окно контекста и меню шести падежных форм pymorphy3 (morph.py), одним
вызовом gateway просит модель вернуть выбранные формы по номерам вхождений и
проверяет каждую форму на точное совпадение с меню и с приписанным хвостом.
Итог собирается детерминированно: текст вне меток копируется из исходного
reply, не-ФИО значения берутся точно из mapping, каждое ФИО заменяется
выбранной формой из меню. При невалидном или отсутствующем выборе падеж
дают обобщённые правила S05 (morph.py), форма — из того же меню.

Только стандартная библиотека и pymorphy3.
"""
import json
import sys
import urllib.request
from pathlib import Path

from labels import canonical_map, find_labels, load_input, lookup
from morph import (
    context_words,
    gender_hint_of,
    gender_of_parsed,
    menu_forms,
    normalize_case_code,
    parse_fio,
    resolve_case_checked,
    sentence_bounds,
)

HERE = Path(__file__).resolve().parent
MAX_BYTES = 1024 * 1024
WINDOW = 6
GENDER_RU = {"masc": "мужской", "femn": "женский"}


def _key(text: str) -> str:
    """Сравнение форм: пробелы и ё/е как в метрике, регистр не важен."""
    return " ".join(text.replace("ё", "е").replace("Ё", "Е").split()).casefold()


def _window_words(reply: str, start: int, end: int, skip) -> tuple[list, list]:
    sent_s, sent_e = sentence_bounds(reply, start, end)
    left = context_words(reply, sent_s, start, skip)
    right = context_words(reply, end, sent_e, skip)
    return left, right


def occurrences_with_context(reply: str, mapping: dict):
    """Вхождения меток в порядке текста: окно, канон, пол и меню форм ФИО."""
    occurrences = find_labels(reply)
    canon = canonical_map(mapping)
    skip = [(occ["start"], occ["end"]) for occ in occurrences]
    infos = []
    for n, occ in enumerate(occurrences, 1):
        value = lookup(canon, occ["cls"], occ["idx"])
        left, right = _window_words(reply, occ["start"], occ["end"], skip)
        info = {
            "n": n,
            "occ": occ,
            "value": value,
            "before": " ".join(w for _, _, w in left[-WINDOW:]),
            "after": " ".join(w for _, _, w in right[:WINDOW]),
            "gender": None,
            "forms": None,
        }
        if occ["cls"] == "ФИО" and value is not None:
            hint = gender_hint_of(left, right)
            info["gender"] = gender_of_parsed(parse_fio(value), hint)
            info["forms"] = menu_forms(value, hint)
        infos.append(info)
    return infos


def form_hints(infos) -> str:
    """Компактный список вхождений ФИО с меню форм для выбора моделью."""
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


def system_prompt() -> str:
    try:
        return (HERE / "prompt.md").read_text(encoding="utf-8")
    except OSError:
        return ""


def call_model(payload: dict, hints: str, raw: str) -> str | None:
    """Один запрос к gateway за выбором форм; свой цикл повторов не добавляем."""
    base = payload.get("model_base_url")
    model = payload.get("model")
    if not isinstance(base, str) or not base.strip():
        return None
    if not isinstance(model, str) or not model.strip():
        return None
    prompt = system_prompt()
    if not prompt:
        return None
    messages = [{"role": "system", "content": prompt}]
    if hints:
        messages.append({"role": "user", "content": "Task context:\n" + hints})
    messages.append({"role": "user", "content": raw})
    timeout = payload.get("model_request_timeout")
    try:
        timeout = float(timeout) if timeout is not None else 600.0
    except (TypeError, ValueError):
        timeout = 600.0
    request = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(
            {"model": model, "messages": messages},
            ensure_ascii=False, separators=(",", ":"),
        ).encode(errors="backslashreplace"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            return None
        content = json.loads(body)["choices"][0]["message"]["content"]
    except Exception:
        return None
    return content if isinstance(content, str) else None


def parse_selection(content: str):
    """Достаёт {"forms": {"n": "форма"}} или {"cases": {"n": "код"}}."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        while lines and lines[-1].strip().startswith("```"):
            lines.pop()
        text = "\n".join(lines).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        forms: dict[int, str] = {}
        raw_forms = obj.get("forms")
        if isinstance(raw_forms, dict):
            for key, value in raw_forms.items():
                try:
                    number = int(str(key))
                except (TypeError, ValueError):
                    continue
                if isinstance(value, str) and value.strip() and number > 0:
                    forms[number] = value.strip()
        cases: dict[int, str] = {}
        raw_cases = obj.get("cases")
        if isinstance(raw_cases, dict):
            for key, value in raw_cases.items():
                try:
                    number = int(str(key))
                except (TypeError, ValueError):
                    continue
                case = normalize_case_code(value)
                if case is not None and number > 0:
                    cases[number] = case
        return forms, cases
    return {}, {}


def _surname_end_ok(form: str, surname: int | None, tail: str) -> bool:
    """Хвост — жёсткий фильтр: фамилия выбранной формы должна им оканчиваться."""
    if not tail:
        return True
    if surname is None:
        return False
    tokens = form.split()
    if surname >= len(tokens):
        return False
    return tokens[surname].lower().endswith(tail.lower())


def _menu_form(menu, case: str) -> str | None:
    for _code, item_case, form in menu:
        if item_case == case:
            return form
    return None


def choose_forms(reply: str, infos, model_forms: dict, model_cases: dict):
    """Формы ФИО: валидный выбор модели из меню, иначе детерминированные правила."""
    skip = [(info["occ"]["start"], info["occ"]["end"]) for info in infos]
    chosen: dict[int, str] = {}
    prev_case = None
    prev_end = -1
    for info in infos:
        if info["forms"] is None:
            prev_case = None
            continue
        occ = info["occ"]
        menu = info["forms"]
        by_key: dict[str, str] = {}
        for _code, _case, form in menu:
            by_key.setdefault(_key(form), form)
        surname = parse_fio(info["value"])["surname"]
        form = None
        case_from_menu = None
        raw_form = model_forms.get(info["n"])
        if raw_form is not None:
            match = by_key.get(_key(raw_form))
            if match is not None and _surname_end_ok(match, surname, occ["tail"]):
                form = match
                case_from_menu = next(
                    case for _code, case, item in menu if _key(item) == _key(match))
        if form is None:
            preferred = model_cases.get(info["n"])
            if preferred is not None and _menu_form(menu, preferred) is None:
                preferred = None
            case, _hint = resolve_case_checked(
                reply,
                (occ["start"], occ["end"]),
                info["value"],
                skip,
                prev_case,
                prev_end,
                occ["tail"],
                preferred,
            )
            form = _menu_form(menu, case)
            case_from_menu = case
        if form is None:
            form = info["value"]
            case_from_menu = None
        chosen[info["n"]] = form
        prev_case = case_from_menu
        prev_end = occ["end"]
    return chosen


def build_text(reply: str, infos, chosen: dict) -> str:
    """Текст вне меток — из reply; не-ФИО точно из mapping; ФИО — выбранная форма."""
    out, pos = [], 0
    for info in infos:
        occ = info["occ"]
        out.append(reply[pos:occ["start"]])
        if occ["cls"] != "ФИО":
            value = info["value"]
            out.append(value if value is not None else occ["surface"])
        else:
            form = chosen.get(info["n"])
            if form is None:
                form = info["value"] if info["value"] is not None else occ["surface"]
            out.append(form)
        pos = occ["end"]
    out.append(reply[pos:])
    return "".join(out)


def deterministic_answer(reply: str, mapping: dict) -> str:
    """Запасной путь без модели: формы из меню по правилам S05."""
    infos = occurrences_with_context(reply, mapping)
    chosen = choose_forms(reply, infos, {}, {})
    return json.dumps({"text": build_text(reply, infos, chosen)}, ensure_ascii=False)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        raw = payload["input"]
        if not isinstance(raw, str):
            raise ValueError("input must be a string")
        task = load_input(raw)
    except Exception:
        print(json.dumps({"answer": json.dumps({"text": ""}, ensure_ascii=False)},
                         ensure_ascii=False))
        return
    try:
        reply = task["reply"]
        mapping = task.get("mapping") or {}
        infos = occurrences_with_context(reply, mapping)
        chosen: dict[int, str] = {}
        if infos and any(info["forms"] for info in infos):
            content = call_model(payload, form_hints(infos), raw)
            model_forms, model_cases = parse_selection(content) if content else ({}, {})
            chosen = choose_forms(reply, infos, model_forms, model_cases)
        answer = json.dumps({"text": build_text(reply, infos, chosen)},
                            ensure_ascii=False)
    except Exception:
        try:
            answer = deterministic_answer(task["reply"], task.get("mapping") or {})
        except Exception:
            answer = json.dumps({"text": task.get("reply", "")}, ensure_ascii=False)
    print(json.dumps({"answer": answer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
