"""Сущностный F1 для ответов mask — диагностика рядом с метрикой арены (не оптимизируется).

    uv run python tools/f1.py --data DATA.jsonl --answers A/answers.jsonl [B/answers.jsonl ...]

Сущность — спан эталона (метка + границы), предсказание — интервал одной метки ответа. Границы
сравниваются в токенах (`[^\\W_]+`), поэтому пунктуация и пробелы на краях не влияют. Предсказания
целиком внутри нейтральной зоны (`ignore`: реквизиты организаций, выдача паспорта) не считаются.

Режимы совпадения (как в SemEval-2013 / nervaluate):
- strict  — те же границы и та же метка;
- exact   — те же границы, метка любая;
- type    — пересечение и та же метка;
- partial — те же границы = 1, пересечение = 0.5, метка любая.
Усреднение: micro (TP/FP/FN суммируются по классам) и macro (среднее F1 по классам, которые есть в
эталоне или в ответе). В strict и type ошибка метки — это FP в классе ответа и FN в классе эталона.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "case" / "metric"))

from pii_metric import Invalid, load_policy, reconstruct, tokens  # noqa: E402

MODES = ("strict", "exact", "type", "partial")


def tok_range(toks: list[tuple[int, int]], a: int, b: int) -> tuple[int, int] | None:
    idx = [i for i, (s, e) in enumerate(toks) if s < b and a < e]
    return (idx[0], idx[-1]) if idx else None


def units(text: str, ref: dict, answer: str, policy: dict) -> tuple[list, list]:
    toks = tokens(text)
    gold = []
    for s in ref["spans"]:
        r = tok_range(toks, s["start"], s["end"])
        if r:
            gold.append((*r, s["label"]))
    ignore = [r for s in ref.get("ignore", []) if (r := tok_range(toks, s["start"], s["end"]))]
    try:
        intervals = reconstruct(text, answer, policy)
    except Invalid:
        intervals = []
    pred = []
    for a, b, lbl in intervals:
        r = tok_range(toks, a, b)
        if r is None:
            continue
        in_ignore = any(i0 <= r[0] and r[1] <= i1 for i0, i1 in ignore)
        touches_gold = any(g0 <= r[1] and r[0] <= g1 for g0, g1, _ in gold)
        if touches_gold or not in_ignore:
            pred.append((*r, lbl))
    return gold, pred


def match(gold: list, pred: list, mode: str) -> tuple[dict, dict, dict]:
    """Жадное сопоставление один-к-одному. Возвращает TP (с весом), FP, FN по классам."""
    tp: dict[str, float] = {}
    fp: dict[str, float] = {}
    fn: dict[str, float] = {}

    def ok(g, p) -> float:
        same = g[0] == p[0] and g[1] == p[1]
        overlap = g[0] <= p[1] and p[0] <= g[1]
        same_lbl = g[2] == p[2]
        if mode == "strict":
            return 1.0 if same and same_lbl else 0.0
        if mode == "exact":
            return 1.0 if same else 0.0
        if mode == "type":
            return 1.0 if overlap and same_lbl else 0.0
        return 1.0 if same else 0.5 if overlap else 0.0

    pairs = sorted(((ok(g, p), gi, pi) for gi, g in enumerate(gold) for pi, p in enumerate(pred)), reverse=True)
    used_g, used_p = set(), set()
    for w, gi, pi in pairs:
        if w == 0 or gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        lbl = gold[gi][2]
        tp[lbl] = tp.get(lbl, 0) + w
        # недобранная доля в partial — и пропуск, и лишнее
        if w < 1:
            fn[lbl] = fn.get(lbl, 0) + (1 - w)
            fp[pred[pi][2]] = fp.get(pred[pi][2], 0) + (1 - w)
    for gi, g in enumerate(gold):
        if gi not in used_g:
            fn[g[2]] = fn.get(g[2], 0) + 1
    for pi, p in enumerate(pred):
        if pi not in used_p:
            fp[p[2]] = fp.get(p[2], 0) + 1
    return tp, fp, fn


def f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def evaluate(examples: list[dict], answers: dict[str, str], policy: dict) -> dict:
    out = {}
    pairs = [units(ex["input"]["text"], ex["reference"], answers.get(ex["id"], ""), policy) for ex in examples]
    for mode in MODES:
        TP: dict[str, float] = {}
        FP: dict[str, float] = {}
        FN: dict[str, float] = {}
        for gold, pred in pairs:
            for acc, part in zip((TP, FP, FN), match(gold, pred, mode), strict=True):
                for k, v in part.items():
                    acc[k] = acc.get(k, 0) + v
        classes = sorted(set(TP) | set(FP) | set(FN))
        per = {c: round(f1(TP.get(c, 0), FP.get(c, 0), FN.get(c, 0)), 4) for c in classes}
        out[mode] = {"micro": round(f1(sum(TP.values()), sum(FP.values()), sum(FN.values())), 4),
                     "macro": round(sum(per.values()) / len(per), 4) if per else 1.0, "per_class": per}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--answers", type=Path, nargs="+", required=True)
    p.add_argument("--per-class", action="store_true")
    a = p.parse_args()
    examples = [json.loads(x) for x in a.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    for e in examples:  # формат арены хранит input/reference JSON-строками
        for k in ("input", "reference"):
            if isinstance(e[k], str):
                e[k] = json.loads(e[k])
    examples = [e for e in examples if e["input"]["task"] == "mask"]
    policy = load_policy()
    res = {}
    for path in a.answers:
        ans = {r["id"]: r["answer"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        res[path.parent.name] = evaluate(examples, ans, policy)
    print(json.dumps(res if a.per_class else {k: {m: {x: v[m][x] for x in ("micro", "macro")} for m in MODES}
                                               for k, v in res.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
