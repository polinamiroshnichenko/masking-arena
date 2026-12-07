# Результаты замеров (сырые)

| Путь | Что | Команда |
|---|---|---|
| `baseline/train/` | ответы, статистика по примерам, отчёт baseline на train | README → «Как воспроизвести» |
| `baseline/public_score.json` | только общий public-score baseline, в т.ч. по кампаниям mask / unmask (подробности — у оператора) | `tools/evaluate.py` на `operator/data/public.jsonl`; по кампаниям — после `tools/select_task.py` |
| `metric_sensitivity/` | эталонные и жульнические стратегии, сравнение с F1/F2 | `tools/reference_strategies.py` |
| `data/train_stats.json` | статистика генерации train (покрытие классов семействами, частоты) | `generate.py` (stderr) |
| `data/bootstrap_baseline.json` | SE score baseline от размера набора | `tools/bootstrap.py` |
| `data/bootstrap_paired_probe.json` | SE парной разности baseline и пробы | `tools/bootstrap.py --paired` |
| `probes/robust_placeholders/` | проба (не кандидат кампании): baseline + нормализация искажённых меток; train 0.344 | — |
| `arena_smoke_metric.txt` | freeze/verify пакета и сверка оценки с кодом арены | `tools/arena_smoke.py` |
| `arena_smoke_runner.txt` | baseline через Docker-образ runner арены | `tools/runner_smoke.sh` |
| `evolution/<кампания>/` (`mask2`, `unmask2`, `mask3`; пилот — `mask`) | экспорт журнала арены (`export.json`), кривая и AUC (`curve.*`), отчёт с родословной (`report.md`) | `tools/evolution_report.py <кампания>` |
| `evolution/<кампания>/candidates/S..` | код всех предложенных решений, включая неудачные, в том виде, в каком их оценила арена | копия снимков из состояния оценщика |
| `evolution/<кампания>/research/` | записи исследователя: findings, карта методов, ревью, выбор финалистов, условия, `preparation.md`, пакет финалистов | копия из рабочей копии кампании |
| `evolution/<кампания>/private.json` | итог private: оценки финалистов (record оценщика), baseline (`tools/evaluate.py`), для `mask2` — IoU и F1/F2 | `tools/classic_metrics.py`, `tools/evaluate.py` (оператор) |
| `ablations/summary.json` | абляции на public: S12 без natasha, S10 без LLM, baseline | `tools/evaluate.py` (оператор) |
| `data/bootstrap_v2_{mask,unmask}.json` | шум метрики v2 на финалистах: SE score и SE парной разности | `tools/details_to_per_example.py` + `tools/bootstrap.py` |
| `charts/` | графики: переобучение, шум v2, пилотные графики ЧП2 | `tools/charts.py` |
| `skill/` | тест навыка агентом OpenCode: журналы событий, результаты, итоги проверки | `skill/tests/run_opencode.sh` |
| `evolution/<кампания>/traces/` | трейсы исследователя: сессии Claude Code (stream-json, gzip); ключей и токенов нет (проверено по 31 значению) | копия `operator/arena/<кампания>/logs/researcher-*.jsonl` |
