"""Aggregate §5.11 seed reports (cross-validated GBM + prefix-consistent MIM-Net).

Reads per-seed reports written by evaluate_gbm, evaluate_mimnet_prefix and
evaluate_mimnet_delbot, and writes mean/sd/min/max across seeds per prefix.
Seeds share the same test sessions, so the spread reflects training
variability only, not test-sampling uncertainty.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "seeds": len(array),
    }


def _load(directory: Path):
    paths = sorted(directory.glob("seed_*.json"))
    if not paths:
        raise FileNotFoundError(f"No seed reports in {directory}")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _summarize(reports, getter):
    """getter(report, prefix) -> dict of metric name -> value."""
    prefixes = sorted({p for report in reports for p in report["_prefixes"]}, key=float)
    summary = {}
    for prefix in prefixes:
        rows = [getter(report, prefix) for report in reports if prefix in report["_prefixes"]]
        names = sorted({name for row in rows for name in row})
        summary[prefix] = {name: _stats([row.get(name) for row in rows]) for name in names}
    return summary


def _metric_row(metric, extra=None):
    row = {
        "humans": metric["humans"],
        "bots": metric["bots"],
        "roc_auc": metric.get("roc_auc"),
        "pr_auc": metric.get("pr_auc"),
        "ece_10_bins": metric.get("expected_calibration_error_10_bins"),
        "fpr_at_0_5": metric.get("fpr_at_0_5"),
        "tpr_at_0_5": metric.get("tpr_at_0_5"),
    }
    row.update(extra or {})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.results_root

    gbm_phase1 = _load(root / "gbm_phase1_cv")
    gbm_delbot = _load(root / "gbm_delbot_cv")
    mim_phase1 = _load(root / "mimnet_prefix_phase1")
    mim_delbot = _load(root / "mimnet_prefix_delbot")

    def normalize_prefix(key):
        return f"{float(key):g}"

    for report in gbm_phase1 + gbm_delbot + mim_phase1:
        report["_prefixes"] = {normalize_prefix(k) for k in report["prefix_metrics"]}
        report["_by"] = {normalize_prefix(k): v for k, v in report["prefix_metrics"].items()}
    for report in mim_delbot:
        comparison = report["prefix_metrics_and_gbm_comparison"]
        report["_prefixes"] = {normalize_prefix(k) for k in comparison}
        report["_by"] = {normalize_prefix(k): v for k, v in comparison.items()}

    def gbm_row(report, prefix):
        metric = report["_by"][prefix]
        return _metric_row(metric, {
            "fpr_at_oof_threshold": metric.get("fpr_at_oof_threshold"),
            "tpr_at_oof_threshold": metric.get("tpr_at_oof_threshold"),
        })

    def mim_phase1_row(report, prefix):
        metric = report["_by"][prefix]
        at = metric["at_validation_threshold"]
        return _metric_row(metric, {
            "fpr_at_validation_threshold": at["fpr"],
            "tpr_at_validation_threshold": at["tpr"],
        })

    def mim_delbot_row(report, prefix):
        block = report["_by"][prefix]
        row = _metric_row(block["mimnet"])
        row["gbm_same_rows_roc_auc"] = block["gbm_same_sessions"]["roc_auc"]
        row["roc_auc_difference_mimnet_minus_gbm"] = block["roc_auc_difference_mimnet_minus_gbm"]
        return row

    summary = {
        "note": (
            "Mean/sd across training seeds on identical test sessions; this is "
            "training variability, not test-sampling uncertainty. Phase-1 test "
            "has 15 humans; DELBOT is a synthetic circle-task domain and its "
            "FPR is not a deployment estimate. Cohorts below 50 per class "
            "(Phase-1 everywhere, DELBOT 5 s and 10 s humans) are underpowered."
        ),
        "gbm_cv": {
            "phase1_test": _summarize(gbm_phase1, gbm_row),
            "delbot": _summarize(gbm_delbot, gbm_row),
        },
        "mimnet_prefix": {
            "phase1_test": _summarize(mim_phase1, mim_phase1_row),
            "delbot_matched_to_gbm_rows": _summarize(mim_delbot, mim_delbot_row),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {args.out}")


if __name__ == "__main__":
    main()
