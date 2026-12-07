#!/usr/bin/env python3
"""Барьер ПДн: маскирование русского текста перед внешней LLM и восстановление значений в её ответе.

    python pii_barrier.py mask   --input doc.txt   --table table.json   > masked.txt
    python pii_barrier.py unmask --input reply.txt --table table.json   > restored.txt
    python pii_barrier.py unmask --input reply.txt --table table.json --no-llm   # без модели, только правила

mask   — решатель S12 арены (`mask2`, private 0.912): теггер + арбитр реквизитов, без сети.
unmask — решатель S10 арены (`unmask2`, private 0.919): меню падежных форм pymorphy3 + один вызов LLM + сборка.
Код решателей — побайтно тот, что оценён на private (`mask_s12/`, `unmask_s10/`).

LLM для unmask: любой OpenAI-совместимый API. Переменные окружения:
  PII_LLM_BASE_URL   (по умолчанию https://openrouter.ai/api/v1)
  PII_LLM_MODEL      (по умолчанию deepseek/deepseek-v4.1-flash-1017 — модель, с которой решение выращено)
  PII_LLM_API_KEY или PII_LLM_API_KEY_FILE
  PII_LLM_PARAMS     (JSON, по умолчанию {"reasoning": {"enabled": false}} — как в арене)
Решатель обращается к локальному прокси без ключа; прокси добавляет ключ и параметры, как gateway арены. Если ключа
нет или модель не ответила, S10 сам переходит на детерминированный путь (правила управления падежом).
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MASK_DIR, UNMASK_DIR = HERE / "mask_s12", HERE / "unmask_s10"
SOLVER_TIMEOUT = 600


def run_solver(directory: Path, payload: dict) -> str:
    # как харнес арены: -E -s (каталог решателя в sys.path для его модулей), stdin — JSON задачи
    proc = subprocess.run([sys.executable, "-E", "-s", str(directory / "solve.py")],
                          input=json.dumps(payload, ensure_ascii=False).encode(errors="backslashreplace"),
                          capture_output=True, cwd=directory, timeout=SOLVER_TIMEOUT)
    if proc.returncode:
        raise SystemExit(f"решатель {directory.name} завершился с кодом {proc.returncode}:\n"
                         f"{proc.stderr.decode(errors='replace')[-2000:]}")
    return json.loads(proc.stdout)["answer"]


class Proxy(http.server.ThreadingHTTPServer):
    """Локальный OpenAI-совместимый прокси: добавляет ключ и параметры генерации, два повтора при сбое."""

    def __init__(self, upstream: str, model: str, key: str, params: dict):
        self.upstream, self.model, self.key, self.params = upstream.rstrip("/"), model, key, params
        super().__init__(("127.0.0.1", 0), ProxyHandler)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # тишина в stderr
        pass

    def do_POST(self) -> None:  # noqa: N802
        srv: Proxy = self.server  # type: ignore[assignment]
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        body = {**srv.params, **body, "model": srv.model}
        path = self.path[len("/v1"):] if self.path.startswith("/v1") else self.path
        req = urllib.request.Request(srv.upstream + path, data=json.dumps(body, ensure_ascii=False).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {srv.key}"}, method="POST")
        status, data = 502, b'{"error": "upstream unavailable"}'
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    status, data = r.status, r.read()
                break
            except urllib.error.HTTPError as e:
                status, data = e.code, e.read()
                if e.code < 500 and e.code != 429:
                    break
            except OSError:
                continue
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


_MORPH = None


def _restore_case(src: str, form: str) -> str:
    if src.isupper():
        return form.upper()
    return form[:1].upper() + form[1:] if src[:1].isupper() else form


def to_nominative(fio: str) -> str:
    """ФИО из таблицы mask стоит в падеже исходного текста («для Крутиковой Валерии Олеговны»), а S10, как данные
    кейса unmask, строит меню падежей от именительной формы. Связка: приводим ФИО к именительному (pymorphy3)."""
    global _MORPH
    try:
        import pymorphy3
    except ImportError:
        return fio
    _MORPH = _MORPH or pymorphy3.MorphAnalyzer()
    parts = re.split(r"(\s+)", fio)
    words = [w for w in parts if w.strip() and re.fullmatch(r"[А-Яа-яЁё-]{2,}", w)]
    # род: по отчеству, иначе — общий для всех слов (у «Валерии» есть и мужской разбор «Валерий», предл. п.)
    def genders(w: str, kinds: set[str]) -> set[str]:
        return {p.tag.gender for p in _MORPH.parse(w)
                if kinds & p.tag.grammemes and p.tag.gender and "sing" in p.tag.grammemes}
    patr = set().union(*(genders(w, {"Patr"}) for w in words)) if words else set()
    common = set.intersection(*(genders(w, {"Surn", "Name", "Patr"}) or {"masc", "femn"} for w in words)) \
        if words else set()
    gender = next(iter(patr)) if len(patr) == 1 else next(iter(common)) if len(common) == 1 else None
    out = []
    for w in parts:
        if w not in words:
            out.append(w)
            continue
        cands = [p for p in _MORPH.parse(w) if {"Surn", "Name", "Patr"} & p.tag.grammemes
                 and "plur" not in p.tag.grammemes and (gender is None or p.tag.gender in (gender, None))]
        if not cands or any("nomn" in p.tag.grammemes for p in cands):
            out.append(w)
            continue
        form = cands[0].inflect({"nomn"})
        out.append(_restore_case(w, form.word) if form else w)
    return "".join(out)


def fix_initial_dot(table: dict) -> dict:
    """S12 оставляет точку после последнего инициала («Самойлов Г. Д[.]») вне метки; возвращаем её в значение."""
    mt, reps, out, pos = table["masked_text"], table["replacements"], [], 0
    for m, r in zip(re.finditer(r"\[ФИО_\d+\]|\[[А-ЯЁA-Z_]+_\d+\]", mt), reps, strict=False):
        out.append(mt[pos : m.end()])
        pos = m.end()
        if m.group().startswith("[ФИО") and re.search(r"(^|\s)[А-ЯЁA-Z]$", r["original"]) and mt[pos : pos + 1] == ".":
            r["original"] += "."
            pos += 1
    out.append(mt[pos:])
    return {"masked_text": "".join(out), "replacements": reps}


def llm_key() -> str:
    if os.environ.get("PII_LLM_API_KEY"):
        return os.environ["PII_LLM_API_KEY"]
    if os.environ.get("PII_LLM_API_KEY_FILE"):
        return Path(os.environ["PII_LLM_API_KEY_FILE"]).expanduser().read_text().strip()
    return ""


def read_input(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def cmd_mask(a: argparse.Namespace) -> None:
    text = read_input(a.input)
    answer = json.loads(run_solver(MASK_DIR, {"input": json.dumps({"task": "mask", "text": text}, ensure_ascii=False),
                                              "assets_dir": "/assets"}))
    table = fix_initial_dot({"masked_text": answer["masked_text"], "replacements": answer["replacements"]})
    Path(a.table).write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.write(table["masked_text"])


def cmd_unmask(a: argparse.Namespace) -> None:
    reply = read_input(a.input)
    table = json.loads(Path(a.table).read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for r in table["replacements"]:
        value = to_nominative(r["original"]) if r["placeholder"].startswith("[ФИО") else r["original"]
        mapping.setdefault(r["placeholder"], value)
    payload = {"input": json.dumps({"task": "unmask", "mapping": mapping, "reply": reply}, ensure_ascii=False),
               "assets_dir": "/assets"}
    key = "" if a.no_llm else llm_key()
    proxy = None
    if key:
        params = json.loads(os.environ.get("PII_LLM_PARAMS", '{"reasoning": {"enabled": false}}'))
        proxy = Proxy(os.environ.get("PII_LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                      os.environ.get("PII_LLM_MODEL", "deepseek/deepseek-v4.1-flash-1017"), key, params)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        payload |= {"model": proxy.model, "model_base_url": proxy.base_url, "model_request_timeout": 300}
    elif not a.no_llm:
        print("pii_barrier: ключ LLM не задан — восстановление правилами без модели (качество ниже)", file=sys.stderr)
    try:
        answer = run_solver(UNMASK_DIR, payload)
    finally:
        if proxy:
            proxy.shutdown()
    try:  # метрика кейса принимает и JSON {"text": ...}, и готовый текст
        obj = json.loads(answer)
        answer = obj["text"] if isinstance(obj, dict) and isinstance(obj.get("text"), str) else answer
    except ValueError:
        pass
    sys.stdout.write(answer)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mask", help="заменить ПДн метками; таблица замен — в --table")
    m.add_argument("--input", default="-", help="файл с текстом или - (stdin)")
    m.add_argument("--table", required=True, help="куда записать таблицу замен (JSON)")
    m.set_defaults(func=cmd_mask)
    u = sub.add_parser("unmask", help="вернуть значения в ответ модели по таблице замен")
    u.add_argument("--input", default="-", help="файл с ответом модели или - (stdin)")
    u.add_argument("--table", required=True, help="таблица замен, записанная командой mask")
    u.add_argument("--no-llm", action="store_true", help="без модели: только правила управления падежом")
    u.set_defaults(func=cmd_unmask)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
