"""Aggregate per-seed train_multitask_gbm reports into mean/sd per cell.

Seeds share the same DELBOT sessions, so the sd reflects fold-assignment and
training variability; per-seed session-bootstrap CIs are summarized by their
mean bounds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _collect(node, path, sink):
    if isinstance(node, dict) and "roc_auc" in node:
        sink.setdefault(path, []).append(node)
        return
    if isinstance(node, dict):
        for key, value in node.items():
            _collect(value, path + (key,), sink)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    reports = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(args.report_dir.glob("seed_*.json"))]
    if not reports:
        raise FileNotFoundError(f"No seed_*.json in {args.report_dir}")
    cells: dict[tuple, list[dict]] = {}
    for report in reports:
        for section in ("generator_holdout", "source_holdout", "final_model_phase1_official_test"):
            _collect(report.get(section, {}), (section,), cells)

    summary = {}
    for path, metrics in sorted(cells.items()):
        aucs = np.array([m["roc_auc"] for m in metrics])
        cell = {
            "seeds": len(metrics),
            "humans": metrics[0]["humans"],
            "bots": metrics[0]["bots"],
            "minimum_50_per_class_met": metrics[0]["minimum_50_per_class_met"],
            "roc_auc_mean": float(aucs.mean()),
            "roc_auc_sd": float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0,
            "roc_auc_95ci_mean_bounds": [
                float(np.mean([m["roc_auc_95ci_session_bootstrap"][0] for m in metrics])),
                float(np.mean([m["roc_auc_95ci_session_bootstrap"][1] for m in metrics])),
            ],
        }
        for key in ("fpr_at_5pct_validation_human_threshold", "tpr_at_5pct_validation_human_threshold"):
            if key in metrics[0]:
                cell[key + "_mean"] = float(np.mean([m[key] for m in metrics]))
        node = summary
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = cell
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary of {len(reports)} seeds to {args.out}")


if __name__ == "__main__":
    main()
