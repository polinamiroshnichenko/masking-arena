"""Оценки по примерам из состояния оценщика арены → формат per_example.jsonl (как у tools/evaluate.py).

    uv run python tools/details_to_per_example.py \
        'operator/arena/mask2/state/public/*/public/*/details/S12.json' operator/noise/mask2-S12.jsonl

Нужен для бутстрэпа шума метрики (tools/bootstrap.py) на ответах, которые арена уже оценила, без новых прогонов.
Если файлов по шаблону несколько (повторные проверки), берётся последний по имени пути.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def main() -> None:
    files = sorted(glob.glob(sys.argv[1]))
    if not files:
        raise SystemExit(f"нет файлов: {sys.argv[1]}")
    d = json.loads(Path(files[-1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for e in d["examples"]:
            f.write(json.dumps({"id": e["example_id"], "score": e["score"], "statistics": e["statistics"]},
                               ensure_ascii=False) + "\n")
    print(json.dumps({"candidate": d["candidate_id"], "examples": len(d["examples"]),
                      "score": d["aggregation"]["score"]}))


if __name__ == "__main__":
    main()
