"""Внешняя проверка на открытом наборе redmadrobot-rnd/pii_benchmark (MIT): реальные тексты вне нашего генератора.

    # 1. набор (test.csv с https://huggingface.co/datasets/redmadrobot-rnd/pii_benchmark) → формат кейса
    python -I tools/external_rmr.py convert test.csv operator/external/rmr.jsonl
    # 2. ответы решателя
    uv run --with natasha==1.6.0 --with setuptools==75.8.0 python tools/evaluate.py \
        --candidate results/evolution/mask2/candidates/S12 --data operator/external/rmr.jsonl \
        --out operator/external/S12
    # 3. оценка среза
    uv run python tools/external_rmr.py score operator/external/rmr.jsonl operator/external/S12/answers.jsonl

Срез сопоставим со схемой кейса:
- адресные группы без улицы и дома (только город, регион, страна) — нейтральная зона: в кейсе это не ПДн;
- маски ДАТА_РОЖДЕНИЯ и СЧЕТ из ответа снимаются: этих классов в разметке набора нет;
- документы с программным кодом (> 15 символов из `{}();=<>`) не входят: схема кейса не размечает идентификаторы в коде.
Печатаются метрика v2 и доля открытых сущностей по срезу, а также span-level F1 по протоколу авторов набора
(грубые категории, склейка соседних спанов, совпадение по пересечению).
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MAP = {"FIRST_NAME": "ФИО", "LAST_NAME": "ФИО", "MIDDLE_NAME": "ФИО", "COUNTRY": "АДРЕС", "REGION": "АДРЕС",
       "DISTRICT": "АДРЕС", "CITY": "АДРЕС", "STREET": "АДРЕС", "HOUSE": "АДРЕС", "PHONE": "ТЕЛЕФОН", "EMAIL": "EMAIL",
       "PASSPORT": "ПАСПОРТ", "INN": "ИНН", "SNILS": "СНИЛС", "CREDIT_CARD": "КАРТА"}
COARSE = {"FIRST_NAME": "PERSON", "LAST_NAME": "PERSON", "MIDDLE_NAME": "PERSON", "COUNTRY": "LOCATION",
          "REGION": "LOCATION", "DISTRICT": "LOCATION", "CITY": "LOCATION", "STREET": "LOCATION", "HOUSE": "LOCATION",
          "SNILS": "RU_DOC_ID", "OMS": "RU_DOC_ID", "MILITARY_ID": "RU_DOC_ID", "BIRTH_CERTIFICATE": "RU_DOC_ID"}
P2C = {"ФИО": "PERSON", "АДРЕС": "LOCATION", "ТЕЛЕФОН": "PHONE", "EMAIL": "EMAIL", "ПАСПОРТ": "PASSPORT",
       "ИНН": "INN", "СНИЛС": "RU_DOC_ID", "КАРТА": "CREDIT_CARD"}


def convert(src: str, dst: str) -> None:
    csv.field_size_limit(10**8)
    rows, bad = [], 0
    for n, r in enumerate(csv.DictReader(open(src, encoding="utf-8"))):
        text, toks, tags = r["text"], json.loads(r["tokens"]), json.loads(r["ner_tags"])
        low, pos, offs = "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in text), 0, []
        try:
            for t in toks:
                i = low.find(t.lower(), pos)
                if i < 0:
                    raise ValueError(t)
                offs.append((i, i + len(t)))
                pos = i + len(t)
        except ValueError:
            bad += 1
            continue
        ents: list[list] = []
        for (a, b), tag in zip(offs, tags, strict=True):
            if tag == "O":
                continue
            bio, typ = tag.split("-", 1)
            if bio == "B" or not ents or ents[-1][2] != typ:
                ents.append([a, b, typ])
            else:
                ents[-1][1] = b
        spans, ignore = [], []
        for k, (a, b, typ) in enumerate(ents):
            (spans if typ in MAP else ignore).append(
                {"start": a, "end": b, "label": MAP.get(typ, typ), "entity": k, "fine": typ})
        meta = {"source": "redmadrobot-rnd/pii_benchmark", "row": n,
                "coarse": [[a, b, COARSE.get(t, t)] for a, b, t in ents]}
        rows.append({"id": f"rmr-{n:05d}", "input": json.dumps({"task": "mask", "text": text}, ensure_ascii=False),
                     "reference": json.dumps({"task": "mask", "spans": spans, "ignore": ignore, "meta": meta},
                                             ensure_ascii=False)})
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"converted": len(rows), "misaligned": bad}))


def is_code(text: str) -> bool:
    return len(re.findall(r"[{}();=<>]", text)) > 15


def aligned_slice(path: str) -> dict:
    data = {}
    for line in open(path, encoding="utf-8"):
        e = json.loads(line)
        text = json.loads(e["input"])["text"]
        if is_code(text):
            continue
        ref = json.loads(e["reference"])
        groups: list[list[dict]] = []
        for s in sorted((s for s in ref["spans"] if s["label"] == "АДРЕС"), key=lambda s: s["start"]):
            if groups and s["start"] - groups[-1][-1]["end"] <= 3:
                groups[-1].append(s)
            else:
                groups.append([s])
        drop = {id(s) for g in groups if not any(x["fine"] in ("STREET", "HOUSE") for x in g) for s in g}
        ref["ignore"] += [s for s in ref["spans"] if id(s) in drop]
        ref["spans"] = [s for s in ref["spans"] if id(s) not in drop]
        data[e["id"]] = {**e, "reference": json.dumps(ref, ensure_ascii=False), "_text": text}
    return data


def strip_classes(answer: str) -> str:
    """Снимает маски ДАТА_РОЖДЕНИЯ и СЧЕТ: этих классов в разметке набора нет."""
    try:
        obj = json.loads(answer)
        mt, reps = obj["masked_text"], obj["replacements"]
    except (ValueError, KeyError, TypeError):
        return answer
    out, kept, pos = [], [], 0
    for m, r in zip(re.finditer(r"\[([А-ЯЁA-Z_]+?)_(\d+)\]", mt), reps, strict=False):
        if m.group(1) in ("ДАТА_РОЖДЕНИЯ", "СЧЕТ"):
            out += [mt[pos : m.start()], r["original"]]
        else:
            out.append(mt[pos : m.end()])
            kept.append(r)
        pos = m.end()
    out.append(mt[pos:])
    return json.dumps({"masked_text": "".join(out), "replacements": kept}, ensure_ascii=False)


def merge(spans: list, text: str) -> list:
    out: list[list] = []
    for a, b, c in sorted(spans):
        if out and out[-1][2] == c and not re.search(r"\w", text[out[-1][1] : a]):
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b, c])
    return out


def score(data_path: str, answer_paths: list[str]) -> None:
    sys.path.insert(0, str(ROOT / "case" / "metric"))
    from pii_metric import aggregate, load_policy, reconstruct, score_example

    pol = load_policy()
    data = aligned_slice(data_path)
    total = sum(1 for _ in open(data_path, encoding="utf-8"))
    print(f"документов в срезе: {len(data)} из {total}")
    for path in answer_paths:
        raw = {r["id"]: r["answer"] for r in map(json.loads, open(path, encoding="utf-8"))}
        stats, n_ent, n_open, cnt = [], 0, 0, {}
        for i, e in data.items():
            text, ans = e["_text"], strip_classes(raw.get(i, ""))
            stats.append(score_example(e, ans, pol)["statistics"])
            ref = json.loads(e["reference"])
            try:
                iv = reconstruct(text, ans, pol)
            except Exception:
                iv = []
            m = [False] * len(text)
            for x, y, _ in iv:
                for z in range(x, y):
                    m[z] = True
            for s in ref["spans"]:
                n_ent += 1
                n_open += not all(m[z] for z in range(s["start"], s["end"]) if not text[z].isspace())
            gold = merge([g for g in ref["meta"]["coarse"]
                          if not (g[2] == "LOCATION" and not any(s["label"] == "АДРЕС" and s["start"] < g[1]
                                                                 and g[0] < s["end"] for s in ref["spans"]))], text)
            pred = merge([(a, b, P2C[label]) for a, b, label in iv if label in P2C], text)
            for g in gold:
                k = cnt.setdefault(g[2], [0, 0, 0, 0])
                k[1] += 1
                k[0] += any(p[2] == g[2] and p[0] < g[1] and g[0] < p[1] for p in pred)
            for p in pred:
                k = cnt.setdefault(p[2], [0, 0, 0, 0])
                k[3] += 1
                k[2] += any(p[2] == g[2] and p[0] < g[1] and g[0] < p[1] for g in gold)
        agg = aggregate(stats, pol)
        s = agg["statistics"]
        tg, ng = sum(v[0] for v in cnt.values()), sum(v[1] for v in cnt.values())
        tp, npred = sum(v[2] for v in cnt.values()), sum(v[3] for v in cnt.values())
        r, p = (tg / ng if ng else 0.0), (tp / npred if npred else 0.0)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        name = Path(path).parent.name
        print(f"{name}: v2 {agg['score']:.3f}  P {s['precision']:.3f}  "
              f"открыто {n_open}/{n_ent} ({n_open / n_ent:.0%})  "
              f"span-F1 {f1:.3f}", {c: round(v, 2) for c, v in s["recall_by_class"].items()})


if __name__ == "__main__":
    if sys.argv[1] == "convert":
        convert(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "score":
        score(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(__doc__)
