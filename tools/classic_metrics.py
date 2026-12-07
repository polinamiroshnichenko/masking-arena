"""Классические метрики маскирования рядом с метрикой v2: IoU по токенам и сущностные F1/F2.

    # ответы финалистов из состояния оценщика арены (оператор): details/*.json private-серии
    uv run python tools/classic_metrics.py --data operator/arena/mask2/data/private.jsonl \
        --details 'operator/arena/mask2/state/private/*/details/*.json'
    # ответы tools/evaluate.py
    uv run python tools/classic_metrics.py --data DATA.jsonl --answers results/x/answers.jsonl --name S12

Определения (ADR-0008, docs/solution.md):
- IoU — по токенам метрики: пересечение / объединение множеств замаскированных и эталонных токенов ПДн; токены
  нейтральной зоны (ignore) не считаются. «IoU+тип» — пересечение только с верной меткой класса.
- Сущностные F1/F2 для барьера: сущность «спрятана», если все её токены под масками (тип и точные границы не
  важны); ложное срабатывание — интервал ответа без пересечения с ПДн и вне ignore. macro — среднее по классам,
  micro — по всем сущностям. «Открыто» — число сущностей, которые остались видны хотя бы частично.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "case" / "metric"))

from pii_metric import aggregate, load_policy, reconstruct, score_example, tokens  # noqa: E402


def fbeta(p: float, r: float, b: float) -> float:
    return (1 + b * b) * p * r / (b * b * p + r) if p + r else 0.0


def evaluate(data: dict, answers: dict[str, str], pol: dict) -> dict:
    inter = union = inter_typed = 0
    tp, fn, ptp, fp = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    stats = []
    for ex_id, ex in data.items():
        text, ref = json.loads(ex["input"])["text"], json.loads(ex["reference"])
        answer = answers.get(ex_id, "")
        stats.append(score_example(ex, answer, pol)["statistics"])
        try:
            iv = reconstruct(text, answer, pol)
        except Exception:  # невалидный ответ — ничего не замаскировано
            iv = []
        lab: list[str | None] = [None] * len(text)
        gold: list[str | None] = [None] * len(text)
        ign = [False] * len(text)
        for a, b, label in iv:
            for i in range(a, b):
                lab[i] = label
        for s in ref["spans"]:
            for i in range(s["start"], s["end"]):
                gold[i] = s["label"]
        for s in ref.get("ignore", []):
            for i in range(s["start"], s["end"]):
                ign[i] = True
        for a, b in tokens(text):
            if any(ign[a:b]) and not any(gold[a:b]):
                continue
            masked, is_gold = all(lab[k] for k in range(a, b)), gold[a] is not None
            if masked and is_gold:
                inter += 1
                inter_typed += lab[a] == gold[a]
            union += masked or is_gold
        ents: dict = {}
        for s in ref["spans"]:
            ents.setdefault(s.get("entity"), []).append(s)
        for spans in ents.values():
            cls = spans[0]["label"]
            toks = [(a, b) for a, b in tokens(text) if any(s["start"] <= a and b <= s["end"] for s in spans)]
            hidden = all(all(lab[k] for k in range(a, b)) for a, b in toks)
            (tp if hidden else fn)[cls] += 1
        for a, b, label in iv:
            if any(gold[a:b]):
                ptp[label] += 1
            elif not all(ign[a:b]):
                fp[label] += 1
    per = {}
    for c in sorted(set(tp) | set(fn)):
        r = tp[c] / (tp[c] + fn[c])
        p = ptp[c] / (ptp[c] + fp[c]) if ptp[c] + fp[c] else 1.0
        per[c] = (p, r)
    big_r = sum(tp.values()) / max(1, sum(tp.values()) + sum(fn.values()))
    big_p = sum(ptp.values()) / max(1, sum(ptp.values()) + sum(fp.values()))
    return {
        "v2": aggregate(stats, pol)["score"],
        "iou": inter / union if union else 1.0,
        "iou_typed": inter_typed / union if union else 1.0,
        "macro_f1": sum(fbeta(p, r, 1) for p, r in per.values()) / len(per),
        "macro_f2": sum(fbeta(p, r, 2) for p, r in per.values()) / len(per),
        "micro_f2": fbeta(big_p, big_r, 2),
        "open_entities": sum(fn.values()),
        "entities": sum(tp.values()) + sum(fn.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--details", help="glob details/*.json оценщика арены (по одному файлу на кандидата)")
    src.add_argument("--answers", type=Path, help="answers.jsonl tools/evaluate.py")
    ap.add_argument("--name", default="candidate")
    ap.add_argument("--json", type=Path, help="сохранить результаты")
    a = ap.parse_args()
    pol = load_policy()
    data = {r["id"]: r for r in map(json.loads, a.data.read_text(encoding="utf-8").splitlines())}
    runs: list[tuple[str, dict]] = []
    if a.details:
        for f in sorted(glob.glob(a.details)):
            d = json.loads(Path(f).read_text(encoding="utf-8"))
            runs.append((d["candidate_id"], {e["example_id"]: e["answer"] for e in d["examples"]}))
    else:
        runs.append((a.name, {r["id"]: r["answer"] for r in map(json.loads, a.answers.read_text().splitlines())}))
    rows = sorted(((n, evaluate(data, ans, pol)) for n, ans in runs), key=lambda x: -x[1]["v2"])
    print(f"{'':6} {'v2':>6} {'IoU':>6} {'IoU+тип':>8} {'macro-F1':>9} {'macro-F2':>9} {'micro-F2':>9} {'открыто':>12}")
    for n, r in rows:
        print(f"{n:6} {r['v2']:6.3f} {r['iou']:6.3f} {r['iou_typed']:8.3f} {r['macro_f1']:9.3f} {r['macro_f2']:9.3f} "
              f"{r['micro_f2']:9.3f} {r['open_entities']:>5}/{r['entities']:<6}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(dict(rows), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
