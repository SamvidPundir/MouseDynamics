from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mope.calibration import binary_metrics
from mope.data import load_delbot_records
from mope.evaluate import (
    _decision_summary,
    _operating_point_metrics,
    _score_records,
)
from mope.train import PREFIXES


METRIC_PREFIXES = (0.5, 1.0, 2.0, 5.0, 10.0)
MINIMUM_CLASS_SESSIONS = 50


def _metrics_by_group(rows: list[dict], group_key: str) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row[group_key]), []).append(row)
    result = {}
    for group, group_rows in groups.items():
        result[group] = {}
        for prefix in METRIC_PREFIXES:
            samples = [
                row for row in group_rows if row["prefix_seconds"] == prefix
            ]
            if samples:
                result[group][str(prefix)] = binary_metrics(
                    np.asarray([row["label"] for row in samples]),
                    np.asarray([row["p_bot"] for row in samples]),
                )
    return result


def _detection_rates_by_group(
    rows: list[dict],
    thresholds: dict[str, dict],
    group_key: str,
) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row[group_key]), []).append(row)
    result = {}
    for group, group_rows in groups.items():
        result[group] = {}
        for prefix in METRIC_PREFIXES:
            samples = [
                row for row in group_rows if row["prefix_seconds"] == prefix
            ]
            if not samples:
                continue
            humans = [row for row in samples if row["label"] == 0]
            bots = [row for row in samples if row["label"] == 1]
            threshold = thresholds.get(str(prefix), {}).get("tau_bot")
            result[group][str(prefix)] = {
                "sessions": len(samples),
                "humans": len(humans),
                "bots": len(bots),
                "bot_tpr_at_0_5": (
                    float(np.mean([row["p_bot"] >= 0.5 for row in bots]))
                    if bots else None
                ),
                "human_fpr_at_0_5": (
                    float(np.mean([row["p_bot"] >= 0.5 for row in humans]))
                    if humans else None
                ),
                "transferred_web_tau_bot": threshold,
                "bot_tpr_at_transferred_web_tau_bot": (
                    float(np.mean([
                        row["calibrated_logit"] >= threshold for row in bots
                    ]))
                    if bots and threshold is not None else None
                ),
                "human_fpr_at_transferred_web_tau_bot": (
                    float(np.mean([
                        row["calibrated_logit"] >= threshold for row in humans
                    ]))
                    if humans and threshold is not None else None
                ),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an existing MoPE-Net checkpoint on DELBOT-Mouse"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    from mope.model import MoPENet

    model = MoPENet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    records = load_delbot_records(
        args.archive,
        coordinate_scale_px=checkpoint["model_config"]["coordinate_scale_px"],
    )
    raw_rows = _score_records(model, records, device, args.batch_size)
    durations = {
        record.session_id: float(record.trajectory.elapsed_seconds[-1])
        for record in records
    }

    calibration = checkpoint.get("calibration", {})
    temperatures = calibration.get("temperatures", {})
    thresholds = calibration.get("two_thresholds", {})
    rows = []
    for row in raw_rows:
        duration = durations[row["session_id"]]
        if duration < row["prefix_seconds"]:
            continue
        prefix_key = str(row["prefix_seconds"])
        calibrated_logit = row["logit"] / float(temperatures.get(prefix_key, 1.0))
        row["calibrated_logit"] = float(calibrated_logit)
        row["p_bot"] = float(torch.sigmoid(torch.tensor(calibrated_logit)))
        row["observed_duration_seconds"] = duration
        rows.append(row)

    prefix_metrics = {}
    prefix_coverage = {}
    for prefix in METRIC_PREFIXES:
        prefix_rows = [row for row in rows if row["prefix_seconds"] == prefix]
        human_count = sum(row["label"] == 0 for row in prefix_rows)
        bot_count = sum(row["label"] == 1 for row in prefix_rows)
        prefix_coverage[str(prefix)] = {
            "human_sessions": human_count,
            "bot_sessions": bot_count,
            "excluded_humans_shorter_than_prefix": sum(
                record.label == 0 and durations[record.session_id] < prefix
                for record in records
            ),
            "excluded_bots_shorter_than_prefix": sum(
                record.label == 1 and durations[record.session_id] < prefix
                for record in records
            ),
            "minimum_50_per_class_met": (
                human_count >= MINIMUM_CLASS_SESSIONS
                and bot_count >= MINIMUM_CLASS_SESSIONS
            ),
        }
        if prefix_rows:
            prefix_metrics[str(prefix)] = binary_metrics(
                np.asarray([row["label"] for row in prefix_rows]),
                np.asarray([row["p_bot"] for row in prefix_rows]),
            )

    operating_rows = [
        row for row in rows if row["prefix_seconds"] in METRIC_PREFIXES
    ]
    decision_rows = [row for row in rows if row["prefix_seconds"] in PREFIXES]
    decision_summary = _decision_summary(decision_rows, thresholds)
    decision_summary["eligible_sessions_at_0_5_seconds"] = sum(
        duration >= 0.5 for duration in durations.values()
    )
    decision_summary["total_sessions"] = len(records)

    report = {
        "model": "MoPE-Net (Branch A + C)",
        "checkpoint": str(args.checkpoint),
        "seed": int(checkpoint.get("args", {}).get("seed", 0)),
        "evaluation": (
            "DELBOT-Mouse circle-task domain evaluation; all listed sessions; "
            "not used for training, model selection, or calibration"
        ),
        "dataset_note": (
            "DELBOT bots are synthetic generator outputs. Participant identities "
            "are not established, so this is not a deployment-population FPR estimate."
        ),
        "sessions": len(records),
        "human_sessions": sum(record.label == 0 for record in records),
        "synthetic_bot_sessions": sum(record.label == 1 for record in records),
        "minimum_sample_requirement_per_class": MINIMUM_CLASS_SESSIONS,
        "prefix_coverage": prefix_coverage,
        "prefix_metrics": prefix_metrics,
        "source_metrics": _metrics_by_group(rows, "source"),
        "family_metrics": _metrics_by_group(rows, "family"),
        "source_detection_rates": _detection_rates_by_group(
            rows, thresholds, "source"
        ),
        "family_detection_rates": _detection_rates_by_group(
            rows, thresholds, "family"
        ),
        "transferred_web_calibration_operating_points": _operating_point_metrics(
            operating_rows, thresholds
        ),
        "web_calibration_thresholds_not_refit_on_delbot": thresholds,
        "time_to_decision_using_transferred_thresholds": decision_summary,
        "parameter_count": model.parameter_count(),
        "predictions": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "predictions"}
    summary["time_to_decision_using_transferred_thresholds"] = {
        key: value
        for key, value in decision_summary.items()
        if key != "per_session"
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved DELBOT report to {args.out}")


if __name__ == "__main__":
    main()
