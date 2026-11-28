"""Mean/sd across seeds of the typicality probe, as a compact JSON + printed table."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def stat(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": round(float(np.mean(values)), 3), "sd": round(float(np.std(values)), 3), "n": len(values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=PROJECT_ROOT / "results" / "typicality_probe")
    args = parser.parse_args()
    reports = defaultdict(list)
    for path in sorted(args.dir.glob("*_seed_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        reports[report["condition"]].append(report)

    summary = {}
    for condition, items in sorted(reports.items()):
        cond = {"seeds": [r["seed"] for r in items], "spec": items[0]["spec"], "delbot": {}, "phase1_test": {}}
        for prefix in items[0]["delbot"]:
            cell = {}
            for kind in ("full", "xy", "dt"):
                for suffix in ("auc", "abs_auc", "human_mean_z"):
                    cell[f"{kind}_{suffix}"] = stat([r["delbot"][prefix][f"{kind}_{suffix}"] for r in items])
                generators = items[0]["delbot"][prefix][f"{kind}_per_generator"]
                cell[f"{kind}_per_generator"] = {
                    g: {"auc": stat([r["delbot"][prefix][f"{kind}_per_generator"][g]["auc"] for r in items]),
                        "bot_mean_z": stat([r["delbot"][prefix][f"{kind}_per_generator"][g]["bot_mean_z"]
                                            for r in items])}
                    for g in generators}
            cell["humans"], cell["bots"] = items[0]["delbot"][prefix]["humans"], items[0]["delbot"][prefix]["bots"]
            cond["delbot"][prefix] = cell
            p1 = {}
            for kind in ("full", "xy", "dt"):
                for suffix in ("auc", "abs_auc", "human_mean_z", "bot_mean_z"):
                    p1[f"{kind}_{suffix}"] = stat([r["phase1_test"][prefix][f"{kind}_{suffix}"] for r in items])
            p1["humans"], p1["bots"] = items[0]["phase1_test"][prefix]["humans"], items[0]["phase1_test"][prefix]["bots"]
            cond["phase1_test"][prefix] = p1
        summary[condition] = cond
    (args.dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m = lambda s: "  -  " if s is None else f"{s['mean']:.2f}"
    print("DELBOT (held-out humans vs all bots) AUC, higher z = bot   |  human mean z")
    for condition, cond in summary.items():
        for prefix, cell in cond["delbot"].items():
            print(f"{condition} {prefix:>4}s full {m(cell['full_auc'])} xy {m(cell['xy_auc'])} "
                  f"dt {m(cell['dt_auc'])} | |z| full {m(cell['full_abs_auc'])} xy {m(cell['xy_abs_auc'])}"
                  f" | human z full {m(cell['full_human_mean_z'])} xy {m(cell['xy_human_mean_z'])}")
    print("\nDELBOT per generator, xy AUC")
    for condition, cond in summary.items():
        for prefix in ("1", "2"):
            per = cond["delbot"][prefix]["xy_per_generator"]
            print(f"{condition} {prefix}s " + "  ".join(f"{g} {m(v['auc'])}" for g, v in per.items()))
    print("\nPhase-1 test AUC (15 humans / 30 bots)")
    for condition, cond in summary.items():
        print(condition + " " + "  ".join(
            f"{p}s full {m(c['full_auc'])} xy {m(c['xy_auc'])} dt {m(c['dt_auc'])}"
            for p, c in cond["phase1_test"].items()))


if __name__ == "__main__":
    main()
