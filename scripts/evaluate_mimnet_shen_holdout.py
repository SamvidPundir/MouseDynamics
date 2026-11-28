"""Evaluate a MIM-Net checkpoint on its reserved ShenStatic human holdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dataset import FeatureStats, MouseWindowDataset, RawCoordinateStats
from dataset.shenstatic_loader import load_shen_sessions
from model.mim_net import MIMNet


@torch.no_grad()
def score_session(
    model: MIMNet,
    session,
    feature_stats: FeatureStats,
    raw_stats: RawCoordinateStats,
    config: dict,
    device: torch.device,
) -> float:
    dataset = MouseWindowDataset(
        [session],
        feature_stats,
        window_len=config["window_len"],
        stride=config["window_len"],
        raw_stats=raw_stats,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    probabilities = []
    for batch in loader:
        output = model(
            batch["raw"].to(device),
            batch["features"].to(device),
            batch["dt_cum"].to(device),
            batch["padding_mask"].to(device),
            batch["aux"].to(device),
        )
        probabilities.extend(torch.sigmoid(output["logits"]).cpu().numpy().tolist())
    if not probabilities:
        raise ValueError(f"No inference windows produced for {session.session_id}")
    return float(np.mean(probabilities))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shen_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    held_out_ids = checkpoint.get("split", {}).get("shen_test_session_ids")
    if not held_out_ids:
        raise ValueError(
            "Checkpoint has no reserved ShenStatic holdout; train with "
            "--shen_human_dir and --shen_test_fraction greater than 0."
        )

    held_out_users = {session_id.split("/")[1] for session_id in held_out_ids}
    sessions = load_shen_sessions(
        args.shen_dir,
        label=0,
        normalize=checkpoint["args"]["normalize"],
        screen_width=checkpoint["args"].get("screen_width"),
        screen_height=checkpoint["args"].get("screen_height"),
        user_ids=held_out_users,
    )
    sessions_by_id = {session.session_id: session for session in sessions}
    missing = sorted(set(held_out_ids) - sessions_by_id.keys())
    if missing:
        raise ValueError(
            f"Checkpoint holdout sessions are missing from {args.shen_dir}: {missing[:5]}"
        )
    held_out = [sessions_by_id[session_id] for session_id in held_out_ids]
    training_ids = set(checkpoint["split"]["train_session_ids"])
    validation_ids = set(checkpoint["split"]["validation_session_ids"])
    overlap = set(held_out_ids) & (training_ids | validation_ids)
    if overlap:
        raise ValueError(
            f"ShenStatic holdout overlaps training/validation sessions: {sorted(overlap)[:5]}"
        )

    config = checkpoint["args"]
    feature_stats = FeatureStats(**checkpoint["feature_stats"])
    raw_stats = RawCoordinateStats(**checkpoint["raw_stats"])
    model = MIMNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    predictions = {
        session.session_id: score_session(
            model, session, feature_stats, raw_stats, config, device,
        )
        for session in held_out
    }
    scores = np.asarray(list(predictions.values()), dtype=np.float64)
    thresholds = {
        "fixed_0_5": 0.5,
        "validation_selected": float(checkpoint["validation_threshold"]),
    }
    report = {
        "model": "MIM-Net",
        "domain": "ShenStatic human-only held-out users",
        "interpretation": "False-positive/score-shift check only; this domain has no bot labels.",
        "held_out_users": sorted({session.session_id.split("/")[1] for session in held_out}),
        "held_out_sessions": len(held_out),
        "overlap_with_training_or_validation": 0,
        "thresholds": {
            name: {
                "value": threshold,
                "flagged_humans": int(np.sum(scores >= threshold)),
                "false_positive_rate": float(np.mean(scores >= threshold)),
            }
            for name, threshold in thresholds.items()
        },
        "p_bot_score_summary": {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "min": float(np.min(scores)),
            "median": float(np.median(scores)),
            "max": float(np.max(scores)),
        },
        "predictions": predictions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2))
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
