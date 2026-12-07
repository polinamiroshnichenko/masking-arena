"""Генерация данных v3 для арены mask (кампания mask3, ADR-0011).

    uv run python -m case.dataset.generator.generate3 --split train --out operator/data_v3/train.jsonl

Каждый split — одна и та же смесь (B-4.2: одно распределение):
- синтетика: генератор v3 (Pools3: v2 + иностранные и смешанные ФИО, паспорт словами, адреса латиницей и в
  «грязных» форматах, код, токенизированный текст) по семействам operator/content_v3 — разбиение семейств и
  форматов 2:1:1 по новому секрету operator/secret_v3.json;
- реальные строки redmadrobot-rnd/pii_train в схеме кейса (real_rmr.py) — по семействам (нормализованный
  шаблон) в пропорции размеров split; семейства, встречающиеся в pii_benchmark, исключены (внешняя проверка).
Доля реальных примеров одинакова во всех split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import render
from . import values as V
from .generate import FAMILY_PATTERN, SPLITS, Pools, classes_in, load_module, stats
from .v2 import build_lexicon
from .v3 import Pools3

V3_SHARE = 0.75  # доля документов типов content_v3 (включая все типы v2) среди синтетики; остальное — типы v1
SPACE_TOK_DEFAULT = 0.08
SIZES = {"train": (1200, 1200), "public": (420, 420), "private": (630, 630)}  # (синтетика, реальные)
REAL_EMPTY_SHARE = 0.15  # доля реальных строк без ПДн кейса (негативы: город, URL, ОМС, код) в реальной части split
# порядок стратификации: семейства с редкими классами идут первыми и делятся 2:1:1 внутри своего блока
STRATA = ("АДРЕС", "ДАТА_РОЖДЕНИЯ", "ПАСПОРТ", "СЧЕТ", "КАРТА", "СНИЛС", "ИНН", "EMAIL", "ТЕЛЕФОН", "ФИО")


def partition_strat(families: dict[str, list[str]], doc_type: str, secret: str) -> dict:
    """Как generate.partition_families, но стратифицированно по классам ПДн в шаблоне (ADR-0011): при случайном
    разбиении v2 шаблоны с адресом почти не попали в private (0.17 адреса на документ против 0.62 в train)."""
    out: dict[str, dict[str, list[tuple[str, str]]]] = {s: {} for s in SPLITS}
    for pos, templates in families.items():
        items = [(f"{doc_type}.{pos}.{i:02d}", t) for i, t in enumerate(templates)]
        if len(items) < 3:
            raise ValueError(f"{doc_type}.{pos}: нужно ≥3 семейств, чтобы каждый split получил своё")
        rng = random.Random(f"{secret}|{doc_type}|{pos}")
        rng.shuffle(items)
        # сортировка устойчивая: порядок внутри блока остаётся случайным
        items.sort(key=lambda it: tuple(c not in classes_in(it[1]) for c in STRATA))
        # сдвиг по шаблону 2:1:1 меняется между типами документов; для трёх семейств — только сдвиги, где каждый
        # split получает своё семейство
        off = rng.randrange(len(FAMILY_PATTERN) if len(items) >= len(FAMILY_PATTERN) else 2)
        for i, item in enumerate(items):
            out[FAMILY_PATTERN[(i + off) % len(FAMILY_PATTERN)]].setdefault(pos, []).append(item)
    return out


def class_rates(parts: dict, types: dict, share: float) -> dict[str, Counter]:
    """Ожидаемое число шаблонов с классом на документ в каждом split: тип документа выбирается по весу, шаблон
    позиции — равновероятно из семейств своего split, тело повторяется в среднем n_body раз."""
    total_w = sum(s.get("weight", 1.0) for s in types.values())
    rates = {s: Counter() for s in SPLITS}
    for t, by_split in parts.items():
        w = share * types[t].get("weight", 1.0) / total_w
        lo, hi = types[t].get("n_body", (1, 1))
        for split, by_pos in by_split.items():
            for pos, items in by_pos.items():
                mult = (lo + hi) / 2 if pos == "body" else 1.0
                for _, tpl in items:
                    for c in classes_in(tpl):
                        rates[split][c] += w * mult / len(items)
    return rates


def partitions(v1_types: dict, v3_types: dict, secret: str, attempts: int = 10000) -> tuple[dict, dict, dict]:
    """Разбиение семейств v1 и v3: в каждом split каждый класс — хотя бы в двух семействах; из `attempts`
    детерминированных попыток берётся та, где ожидаемая частота каждого класса ближе всего одинакова во всех split
    (B-4.2: одно распределение)."""
    best = None
    for attempt in range(attempts):
        p1 = {t: partition_strat(s["families"], t, f"{secret}|v1|{attempt}") for t, s in v1_types.items()}
        p3 = {t: partition_strat(s["families"], t, f"{secret}|v3|{attempt}") for t, s in v3_types.items()}
        cover = {s: Counter() for s in SPLITS}
        for parts in (p1, p3):
            for by_split in parts.values():
                for split, by_pos in by_split.items():
                    for items in by_pos.values():
                        for _, tpl in items:
                            cover[split].update(classes_in(tpl))
        if not all(cover[s][c] >= 2 for s in SPLITS for c in V.PII_LABELS):
            continue
        r1, r3 = class_rates(p1, v1_types, 1 - V3_SHARE), class_rates(p3, v3_types, V3_SHARE)
        rates = {s: r1[s] + r3[s] for s in SPLITS}
        cost = 0.0
        for c in V.PII_LABELS:
            mean = sum(rates[s][c] for s in SPLITS) / len(SPLITS)
            cost += sum(((rates[s][c] - mean) / mean) ** 2 for s in SPLITS)
        if best is None or cost < best[0]:
            best = (cost, attempt, p1, p3, cover, rates)
    if best is None:
        raise RuntimeError("не удалось разбить семейства с покрытием всех классов")
    cost, attempt, p1, p3, cover, rates = best
    info = {
        "attempt": attempt,
        "imbalance": round(cost, 4),
        "families_per_class": {s: dict(c) for s, c in cover.items()},
        "rate_per_class": {s: {c: round(v, 3) for c, v in r.items()} for s, r in rates.items()},
    }
    return p1, p3, info


def synthetic(split: str, n: int, content_v1: Path, content_v3: Path, secret: dict) -> list[dict]:
    f1 = load_module(content_v1 / "families.py")
    f3 = load_module(content_v3 / "families.py")
    seed = secret["partition_seed"]
    pools = Pools3(Pools(load_module(content_v1 / "pools.py"), seed, split), build_lexicon(), seed, split)
    p1, p3, info = partitions(f1.DOC_TYPES, f3.DOC_TYPES, seed)
    print(json.dumps({**info, "styles": pools.styles}, ensure_ascii=False), file=sys.stderr)
    rng = random.Random(f"{secret['split_seeds'][split]}|{split}|v3")
    pick = {}
    for key, types, parts in (("v1", f1.DOC_TYPES, p1), ("v3", f3.DOC_TYPES, p3)):
        names = list(types)
        pick[key] = (names, [types[t].get("weight", 1.0) for t in names], types, parts)
    rows = []
    while len(rows) < n:
        names, weights, types, parts = pick["v3" if rng.random() < V3_SHARE else "v1"]
        t = rng.choices(names, weights=weights)[0]
        spec = {**types[t], "space_tok_prob": types[t].get("space_tok_prob", SPACE_TOK_DEFAULT)}
        pools.foreign_prob = spec.get("foreign_prob", 0.15)
        try:
            ex = render.build_mask_example(t, spec, parts[t][split], rng, pools)
        except ValueError:
            continue
        if not ex["reference"]["spans"]:
            continue
        rows.append(ex)
    return rows


def real_split(family: str, secret: str) -> str:
    """Split семейства реальных строк: доли как у размеров split (train 1200 : public 420 : private 630)."""
    u = int(hashlib.sha256(f"{secret}|real|{family}".encode()).hexdigest()[:12], 16) / 16**12
    total = sum(sum(v) for v in SIZES.values())
    a = sum(SIZES["train"]) / total
    b = a + sum(SIZES["public"]) / total
    return "train" if u < a else "public" if u < b else "private"


def real(split: str, n: int, real_path: Path, bench_path: Path, secret: dict) -> list[dict]:
    bench = {json.loads(x)["family"] for x in bench_path.read_text(encoding="utf-8").splitlines()}
    rows = [json.loads(x) for x in real_path.read_text(encoding="utf-8").splitlines()]
    pool = [r for r in rows if r["family"] not in bench and real_split(r["family"], secret["partition_seed"]) == split]
    rng = random.Random(f"{secret['split_seeds'][split]}|{split}|real")
    rng.shuffle(pool)
    # в источнике 44 % строк без ПДн кейса — реальная половина почти не влияла бы на recall; негативы оставляем
    n_empty = round(REAL_EMPTY_SHARE * n)
    empty = [r for r in pool if not r["spans"]][:n_empty]
    pool = [r for r in pool if r["spans"]][: n - len(empty)] + empty
    rng.shuffle(pool)
    out = []
    for r in pool[:n]:
        out.append(
            {
                "input": {"task": "mask", "text": r["text"]},
                "reference": {
                    "task": "mask",
                    "spans": r["spans"],
                    "ignore": r["ignore"],
                    "meta": {"doc_type": "real_rmr", "source": "redmadrobot-rnd/pii_train", "row": r["row"]},
                },
            }
        )
    if len(out) < n:
        raise RuntimeError(f"{split}: реальных строк {len(out)} < {n}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--content", type=Path, default=Path("operator/content"))
    p.add_argument("--content-v3", type=Path, default=Path("operator/content_v3"))
    p.add_argument("--secret", type=Path, default=Path("operator/secret_v3.json"))
    p.add_argument("--real", type=Path, default=Path("operator/data_v3_real/pii_train.jsonl"))
    p.add_argument("--bench", type=Path, default=Path("operator/data_v3_real/pii_benchmark.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    secret = json.loads(a.secret.read_text())
    n_syn, n_real = SIZES[a.split]
    rows = synthetic(a.split, n_syn, a.content, a.content_v3, secret) + real(a.split, n_real, a.real, a.bench, secret)
    random.Random(f"{secret['split_seeds'][a.split]}|{a.split}|mix").shuffle(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(
                json.dumps(
                    {
                        "id": f"{a.split}-m-{i:05d}",
                        "input": json.dumps(r["input"], ensure_ascii=False),
                        "reference": json.dumps(r["reference"], ensure_ascii=False),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(json.dumps(stats(rows), ensure_ascii=False, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
