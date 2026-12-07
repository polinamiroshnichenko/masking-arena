"""Генерация данных v2 для арены mask (ADR-0009).

    uv run python -m case.dataset.generator.generate2 --split train --n 1200 --out operator/data_v2/train.jsonl

Документ — либо новый тип v2 (operator/content_v2/families.py, по умолчанию 65 %), либо тип v1
(operator/content/families.py). В обоих случаях значения — v2 (Pools2: открытые словари, трудные форматы).
Разбиение по split:
- семейства шаблонов v1 — тем же разбиением, что в v1 (тот же секрет): шаблоны train v1 лежат в Git и не
  должны попасть в public/private v2;
- семейства v2 — своим разбиением 2:1:1 (секрет|v2);
- форматы записи значений (стили адреса, телефона, ФИО, ...) — 2:1:1 по секрету: в public/private есть
  форматы, которых нет в train (кроме одного базового формата на класс, общего для всех split);
- открытые классы значений (фамилии, редкие имена, города, улицы) — 50/25/25 по секрету.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import render
from . import values as V
from .generate import SPLITS, Pools, classes_in, load_module, partition_all, stats
from .v2 import Pools2, build_lexicon

V2_SHARE = 0.75


def partitions(v1_types: dict, v2_types: dict, secret: str) -> tuple[dict, dict, dict]:
    p1, a1, _ = partition_all(v1_types, secret)
    p2, a2, _ = partition_all(v2_types, f"{secret}|v2", min_per_class=1)
    cover = {s: Counter() for s in SPLITS}
    for parts in (p1, p2):
        for by_split in parts.values():
            for split, by_pos in by_split.items():
                for items in by_pos.values():
                    for _, tpl in items:
                        cover[split].update(classes_in(tpl))
    missing = {s: [c for c in V.PII_LABELS if cover[s][c] < 2] for s in SPLITS}
    if any(missing.values()):
        raise RuntimeError(f"классы без покрытия семействами: {missing}")
    return p1, p2, {"v1_attempt": a1, "v2_attempt": a2, "families_per_class": {s: dict(c) for s, c in cover.items()}}


def generate(split: str, n: int, content_v1: Path, content_v2: Path, secret: dict) -> list[dict]:
    f1 = load_module(content_v1 / "families.py")
    f2 = load_module(content_v2 / "families.py")
    seed = secret["partition_seed"]
    base = Pools(load_module(content_v1 / "pools.py"), seed, split)
    pools = Pools2(base, build_lexicon(), seed, split)
    p1, p2, info = partitions(f1.DOC_TYPES, f2.DOC_TYPES, seed)
    print(json.dumps({**info, "styles": pools.styles}, ensure_ascii=False), file=sys.stderr)
    rng = random.Random(f"{secret['split_seeds'][split]}|{split}|v2")
    pick = {}
    for key, types, parts in (("v1", f1.DOC_TYPES, p1), ("v2", f2.DOC_TYPES, p2)):
        names = list(types)
        pick[key] = (names, [types[t].get("weight", 1.0) for t in names], types, parts)
    rows = []
    while len(rows) < n:
        names, weights, types, parts = pick["v2" if rng.random() < V2_SHARE else "v1"]
        t = rng.choices(names, weights=weights)[0]
        try:
            ex = render.build_mask_example(t, types[t], parts[t][split], rng, pools)
        except ValueError:  # редкий случай: значение режет токен — пропускаем, детерминированно
            continue
        if not ex["reference"]["spans"]:
            continue
        rows.append({"id": f"{split}-m-{len(rows):05d}", **ex})
    return rows


def generate_unmask(split: str, n: int, content_v1: Path, content_v2: Path, secret: dict) -> list[dict]:
    """Ответы LLM с метками: 65 % — семейства REPLY_V2, 35 % — REPLY v1 (разбиение v1); значения v2."""
    f1 = load_module(content_v1 / "families.py")
    f2 = load_module(content_v2 / "families.py")
    seed = secret["partition_seed"]
    pools = Pools2(Pools(load_module(content_v1 / "pools.py"), seed, split), build_lexicon(), seed, split)
    r1 = partition_all({"reply": f1.REPLY}, seed, min_per_class=1)[0]["reply"][split]
    r2 = partition_all({"reply_v2": f2.REPLY_V2}, f"{seed}|v2reply", min_per_class=0)[0]["reply_v2"][split]
    rng = random.Random(f"{secret['split_seeds'][split]}|{split}|v2-unmask")
    rows = []
    while len(rows) < n:
        spec, parts = (f2.REPLY_V2, r2) if rng.random() < V2_SHARE else (f1.REPLY, r1)
        try:
            ex = render.build_unmask_example(spec, parts, rng, pools)
        except ValueError:
            continue
        rows.append({"id": f"{split}-u-{len(rows):05d}", **ex})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--task", choices=("mask", "unmask"), default="mask")
    p.add_argument("--content", type=Path, default=Path("operator/content"))
    p.add_argument("--content-v2", type=Path, default=Path("operator/content_v2"))
    p.add_argument("--secret", type=Path, default=Path("operator/secret.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    gen = generate if a.task == "mask" else generate_unmask
    rows = gen(a.split, a.n, a.content, a.content_v2, json.loads(a.secret.read_text()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "input": json.dumps(r["input"], ensure_ascii=False),
                                "reference": json.dumps(r["reference"], ensure_ascii=False)},
                               ensure_ascii=False) + "\n")
    print(json.dumps(stats(rows), ensure_ascii=False, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
