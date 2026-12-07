"""Стресс-тест вариантов метрики mask: порча эталона, «жульнические» стратегии, решения + бутстрэп.

    uv run python tools/metric_stress.py dose --data DATA.jsonl [--limit 400] --out OUT.json
    uv run python tools/metric_stress.py strategies --data DATA.jsonl --out OUT.json
    uv run python tools/metric_stress.py candidates --data DATA.jsonl --answers A/answers.jsonl ... --out OUT.json

dose: в эталонном ответе доля p сущностей портится одним видом ошибки (leak — не закрыта, partial — закрыто
первое слово, wrong_type — чужая метка, fragment — каждое слово своей меткой, overshoot — метка захватывает
соседнее слово, overmask — p·N лишних меток на не-ПДн словах). Порча вложенная: общие случайные числа.
strategies: стратегии из tools/reference_strategies.py (замаскировать всё, всё под ФИО, ...).
candidates: ответы решений + 90%-е бутстрэп-интервалы по документам.

Варианты (все из одной статистики score_mask):
- v2 = H(recall') · √P · min(1, P/0.9)², recall': закрытая сущность с неверным типом = 0.75 (текущая);
- v2_mean — v2 с арифметическим средним по классам (для малых выборок, реальные документы);
- F1_macro / F1_micro — сущностный F1 strict (tools/f1.py).
Диагностика: R_strict (доля целиком закрытых), P, T (верный тип), B (верные границы, в score не входит).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "case" / "metric"))
sys.path.insert(0, str(ROOT / "tools"))
sys.dont_write_bytecode = True

import f1 as F1  # noqa: E402
from pii_metric import TOKEN_RE, aggregate, load_policy, phi, score_example  # noqa: E402
from reference_strategies import mask_spans, strategy  # noqa: E402

KINDS = ("leak", "partial", "wrong_type", "fragment", "overshoot", "overmask")
DOSES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)
STRATEGIES = ("identity", "mask_all_tokens", "mask_all_digits_and_capitals", "oracle_all_as_fio",
              "oracle_swap_numeric", "oracle_plus_all_digits", "oracle_fio_surname_only", "oracle_drop_АДРЕС")


def load(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        for k in ("input", "reference"):
            if not isinstance(r[k], str):
                r[k] = json.dumps(r[k], ensure_ascii=False)
    rows = [r for r in rows if json.loads(r["input"])["task"] == "mask"]
    return rows[:limit] if limit else rows


def designs(stats: list[dict], policy: dict) -> dict[str, float]:
    full = aggregate(stats, policy)
    s = full["statistics"]
    rec = list(s["recall_by_class"].values())
    return {
        "v2": full["score"],
        "v2_mean": sum(rec) / len(rec) * phi(s["precision"], policy),
        "R_strict": sum(s["strict_recall_by_class"].values()) / len(s["strict_recall_by_class"]),
        "P": s["precision"], "T": s["type_accuracy"], "B": s["boundary_accuracy"],
    }


def evaluate(examples: list[dict], answers: dict[str, str], policy: dict) -> tuple[dict, dict]:
    stats = {e["id"]: score_example(e, answers[e["id"]], policy)["statistics"] for e in examples}
    out = designs(list(stats.values()), policy)
    ex = [dict(e, input=json.loads(e["input"]), reference=json.loads(e["reference"])) for e in examples]
    f = F1.evaluate(ex, answers, policy)["strict"]
    out.update(F1_macro=f["macro"], F1_micro=f["micro"])
    return {k: round(v, 4) for k, v in out.items()}, stats


def corrupt(text: str, ref: dict, kind: str, p: float, key: str) -> str:
    """Порча вложенная по p: у каждой сущности своё u ~ U(0,1), портится при u < p."""
    labels = load_policy()["labels"]
    ents: dict = {}
    for i, s in enumerate(ref["spans"]):
        ents.setdefault(s.get("entity", f"s{i}"), []).append((s["start"], s["end"], s["label"]))
    gold_chars = {i for s in ref["spans"] for i in range(s["start"], s["end"])}
    toks = [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
    out = []
    for n, spans in enumerate(ents.values()):
        rng = random.Random(f"{kind}|{key}|{n}")
        multi = sum(1 for t in toks if any(a <= t[0] and t[1] <= b for a, b, _ in spans)) > 1
        hit = rng.random() < p and kind != "overmask" and (multi or kind not in ("partial", "fragment"))
        if not hit:
            out += spans
            continue
        if kind == "leak":
            continue
        if kind == "wrong_type":
            out += [(a, b, rng.choice([x for x in labels if x != lbl])) for a, b, lbl in spans]
        elif kind == "partial":
            a, b, lbl = spans[0]
            m = TOKEN_RE.search(text, a, b)
            out.append((m.start(), m.end(), lbl))
        elif kind == "fragment":
            for a, b, lbl in spans:
                out += [(m.start(), m.end(), lbl) for m in TOKEN_RE.finditer(text, a, b) if m.end() <= b]
        elif kind == "overshoot":
            a, b, lbl = spans[0]
            prev = [t for t in toks if t[1] <= a and not any(i in gold_chars for i in range(*t))]
            out.append((prev[-1][0] if prev and a - prev[-1][1] <= 2 else a, b, lbl))
            out += spans[1:]
    if kind == "overmask":
        free = [t for t in toks if not any(i in gold_chars for i in range(*t))]
        random.Random(f"overmask|{key}").shuffle(free)
        out += [(a, b, "ФИО") for a, b in free[:min(len(free), round(p * len(ents)))]]
    return mask_spans(text, sorted(out))


def write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def cmd_dose(a) -> None:
    policy, examples, res = load_policy(), load(a.data, a.limit), {}
    for kind in KINDS:
        for p in DOSES:
            answers = {e["id"]: corrupt(json.loads(e["input"])["text"], json.loads(e["reference"]), kind, p, e["id"])
                       for e in examples}
            res[f"{kind}@{p}"] = evaluate(examples, answers, policy)[0]
    write(a.out, res)


def cmd_strategies(a) -> None:
    policy, examples, res = load_policy(), load(a.data, a.limit), {}
    for name in ("oracle", *STRATEGIES):
        answers = {e["id"]: strategy(f"{name} + identity", json.loads(e["input"]), json.loads(e["reference"]))
                   for e in examples}
        res[name] = evaluate(examples, answers, policy)[0]
    write(a.out, res)


def cmd_candidates(a) -> None:
    policy, examples, res = load_policy(), load(a.data), {}
    ex = {e["id"]: dict(e, input=json.loads(e["input"]), reference=json.loads(e["reference"])) for e in examples}
    for path in a.answers:
        ans = {r["id"]: r["answer"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        name = path.parent.name
        res[name], stats = evaluate(examples, ans, policy)
        rng = random.Random(f"boot|{name}")
        ids = list(stats)
        boots: dict[str, list[float]] = {k: [] for k in ("v2", "v2_mean", "F1_macro")}
        for _ in range(a.reps):
            sample = [rng.choice(ids) for _ in ids]
            d = designs([stats[i] for i in sample], policy)
            for k in boots:
                if k != "F1_macro":
                    boots[k].append(d[k])
            sub = [dict(ex[i], id=f"{i}#{j}") for j, i in enumerate(sample)]
            boots["F1_macro"].append(F1.evaluate(sub, {f"{i}#{j}": ans[i] for j, i in enumerate(sample)},
                                                 policy)["strict"]["macro"])
        for k, v in boots.items():
            v.sort()
            res[name][f"{k}_ci90"] = [round(v[int(0.05 * len(v))], 4), round(v[int(0.95 * len(v)) - 1], 4)]
    write(a.out, res)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("dose", "strategies", "candidates"):
        s = sub.add_parser(name)
        s.add_argument("--data", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--limit", type=int)
        if name == "candidates":
            s.add_argument("--answers", type=Path, nargs="+", required=True)
            s.add_argument("--reps", type=int, default=200)
    a = p.parse_args()
    {"dose": cmd_dose, "strategies": cmd_strategies, "candidates": cmd_candidates}[a.cmd](a)


if __name__ == "__main__":
    main()
