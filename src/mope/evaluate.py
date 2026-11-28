from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mope.calibration import binary_metrics
from mope.data import PrefixDataset, collate_prefix_batch, load_phase1_records
from mope.train import PREFIXES, _forward


@torch.no_grad()
def _score_records(
    model: torch.nn.Module,
    records: list,
    device: torch.device,
    batch_size: int,
) -> list[dict]:
    model.eval()
    loader = torch.utils.data.DataLoader(
        PrefixDataset(records, PREFIXES),
        batch_size=batch_size,
        collate_fn=collate_prefix_batch,
    )
    rows = []
    for batch in loader:
        outputs = _forward(model, batch, device)
        end_indices = (~batch["padding_mask"].to(device)).sum(dim=1).clamp_min(1) - 1
        indices = torch.arange(len(end_indices), device=device)
        logits = outputs["logits"][indices, end_indices].cpu().numpy()
        for index, logit in enumerate(logits):
            rows.append(
                {
                    "session_id": batch["session_ids"][index],
                    "source": batch["sources"][index],
                    "family": batch["families"][index],
                    "label": int(batch["labels"][index].item()),
                    "prefix_seconds": float(batch["prefix_seconds"][index].item()),
                    "logit": float(logit),
                }
            )
    return rows


def _decision_summary(rows: list[dict], thresholds_by_prefix: dict[str, dict]) -> dict:
    by_session: dict[str, list[dict]] = {}
    for row in rows:
        by_session.setdefault(row["session_id"], []).append(row)
    decisions = []
    for session_id, samples in by_session.items():
        samples.sort(key=lambda item: item["prefix_seconds"])
        label = samples[0]["label"]
        decision = None
        for sample in samples:
            if sample["prefix_seconds"] < 0.5:
                continue
            calibration = thresholds_by_prefix.get(str(sample["prefix_seconds"]), {})
            tau_bot = calibration.get("tau_bot")
            tau_human = calibration.get("tau_human")
            calibrated_logit = sample["calibrated_logit"]
            if tau_bot is not None and calibrated_logit >= tau_bot:
                decision = {"label": 1, "seconds": sample["prefix_seconds"]}
                break
            if tau_human is not None and calibrated_logit <= tau_human:
                decision = {"label": 0, "seconds": sample["prefix_seconds"]}
                break
        decisions.append(
            {
                "session_id": session_id,
                "true_label": label,
                "decision": decision,
            }
        )
    resolved = [item["decision"]["seconds"] for item in decisions if item["decision"]]
    return {
        "minimum_observation_seconds": 0.5,
        "sessions": len(decisions),
        "decided_sessions": len(resolved),
        "decision_coverage": float(len(resolved) / len(decisions)) if decisions else None,
        "median_time_to_decision_seconds": (
            float(np.median(resolved)) if resolved else None
        ),
        "p90_time_to_decision_seconds": (
            float(np.quantile(resolved, 0.9)) if resolved else None
        ),
        "per_session": decisions,
    }


def _operating_point_metrics(
    samples: list[dict],
    thresholds_by_prefix: dict[str, dict],
) -> dict[str, dict]:
    metrics = {}
    for prefix in (1.0, 2.0, 5.0, 10.0):
        rows = [row for row in samples if row["prefix_seconds"] == prefix]
        if not rows:
            continue
        calibration = thresholds_by_prefix.get(str(prefix), {})
        bot_threshold = calibration.get("tau_bot")
        human_threshold = calibration.get("tau_human")
        human_logits = np.asarray(
            [row["calibrated_logit"] for row in rows if row["label"] == 0]
        )
        bot_logits = np.asarray(
            [row["calibrated_logit"] for row in rows if row["label"] == 1]
        )
        metrics[str(prefix)] = {
            "human_sessions": int(len(human_logits)),
            "bot_sessions": int(len(bot_logits)),
            "tau_bot_calibrated_logit": bot_threshold,
            "tau_human_calibrated_logit": human_threshold,
            "bot_tpr_at_tau_bot": (
                None if bot_threshold is None or not len(bot_logits)
                else float(np.mean(bot_logits >= bot_threshold))
            ),
            "human_fpr_at_tau_bot": (
                None if bot_threshold is None or not len(human_logits)
                else float(np.mean(human_logits >= bot_threshold))
            ),
            "human_tnr_at_tau_human": (
                None if human_threshold is None or not len(human_logits)
                else float(np.mean(human_logits <= human_threshold))
            ),
            "bot_fnr_at_tau_human": (
                None if human_threshold is None or not len(bot_logits)
                else float(np.mean(bot_logits <= human_threshold))
            ),
        }
    return metrics


def _group_metrics(rows: list[dict], group_key: str) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row[group_key]), []).append(row)
    result = {}
    for group, group_rows in grouped.items():
        result[group] = {}
        for prefix in (1.0, 2.0, 5.0, 10.0):
            samples = [
                row for row in group_rows if row["prefix_seconds"] == prefix
            ]
            if samples:
                result[group][str(prefix)] = binary_metrics(
                    np.asarray([row["label"] for row in samples]),
                    np.asarray([row["p_bot"] for row in samples]),
                )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MoPE-Net at causal time prefixes")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=Path("."))
    parser.add_argument(
        "--annotation_groups",
        nargs="+",
        required=True,
        help="Phase-1 groups whose official test annotations define this evaluation",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    from mope.model import MoPENet

    model = MoPENet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    records = load_phase1_records(
        args.data_root,
        args.annotation_groups,
        split="test",
        coordinate_scale_px=checkpoint["model_config"]["coordinate_scale_px"],
    )
    rows = _score_records(model, records, device, args.batch_size)

    temperatures = checkpoint.get("calibration", {}).get("temperatures", {})
    thresholds = checkpoint.get("calibration", {}).get("two_thresholds", {})
    for row in rows:
        key = str(row["prefix_seconds"])
        temperature = float(temperatures.get(key, 1.0))
        row["calibrated_logit"] = row["logit"] / temperature
        row["p_bot"] = float(torch.sigmoid(torch.tensor(row["calibrated_logit"])))

    report_by_prefix = {}
    for prefix in (1.0, 2.0, 5.0, 10.0):
        samples = [row for row in rows if row["prefix_seconds"] == prefix]
        if not samples:
            continue
        report_by_prefix[str(prefix)] = binary_metrics(
            np.asarray([sample["label"] for sample in samples]),
            np.asarray([sample["p_bot"] for sample in samples]),
        )
    report = {
        "model": "MoPE-Net (Branch A + C)",
        "checkpoint": str(args.checkpoint),
        "seed": int(checkpoint.get("args", {}).get("seed", 0)),
        "evaluation": "official Phase-1 test annotations; do not use for tuning",
        "annotation_groups": args.annotation_groups,
        "prefix_metrics": report_by_prefix,
        "source_metrics": _group_metrics(rows, "source"),
        "family_metrics": _group_metrics(rows, "family"),
        "operating_point_metrics": _operating_point_metrics(rows, thresholds),
        "calibration_thresholds": thresholds,
        "calibration_sample_counts": {
            key: value.get("human_calibration_sessions")
            for key, value in thresholds.items()
        },
        "time_to_decision": _decision_summary(rows, thresholds),
        "parameter_count": model.parameter_count(),
        "sessions": len(records),
        "predictions": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2))
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
