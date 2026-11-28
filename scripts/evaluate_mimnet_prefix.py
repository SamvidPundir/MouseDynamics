"""Evaluate a prefix-trained MIM-Net checkpoint on the official Phase-1 test
annotations at each prefix duration.

Every prefix is built with preprocessing.track_a_features.build_prefix_session,
the exact transform used in training, so no feature sees events after the
cutoff. Sessions shorter than a prefix are excluded from that prefix (same
eligibility rule as GBM) and denominators are reported per prefix.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset import FeatureStats, MouseWindowDataset, RawCoordinateStats
from scripts.gbm_pipeline import load_phase1_sessions
from model.gbm_model import PREFIX_GRID_S
from model.mim_net import MIMNet
from mope.calibration import binary_metrics
from preprocessing.track_a_features import build_prefix_session

MINIMUM_CLASS_SESSIONS = 50


def load_checkpoint(path: Path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = MIMNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return checkpoint, model


@torch.no_grad()
def score_prefix_sessions(model, checkpoint, prefix_sessions, device, batch_size=32):
    """Mean window probability per prefix session, in input order."""
    config = checkpoint["args"]
    dataset = MouseWindowDataset(
        prefix_sessions,
        FeatureStats(**checkpoint["feature_stats"]),
        window_len=int(config["window_len"]),
        stride=int(config["window_len"]),
        raw_stats=RawCoordinateStats(**checkpoint["raw_stats"]),
    )
    window_probabilities: dict[int, list[float]] = defaultdict(list)
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        outputs = model(
            batch["raw"].to(device),
            batch["features"].to(device),
            batch["dt_cum"].to(device),
            batch["padding_mask"].to(device),
            batch["aux"].to(device),
        )
        probabilities = torch.sigmoid(outputs["logits"]).cpu().numpy()
        for index, probability in zip(batch["session_idx"].tolist(), probabilities):
            window_probabilities[int(index)].append(float(probability))
    scores = []
    for index, session in enumerate(prefix_sessions):
        if not window_probabilities.get(index):
            raise RuntimeError(f"No MIM-Net windows were generated for {session.session_id}")
        scores.append(float(np.mean(window_probabilities[index])))
    return np.asarray(scores, dtype=np.float64)


def _threshold_rates(labels, scores, threshold):
    flagged = scores >= threshold
    return {
        "threshold": float(threshold),
        "fpr": float(flagged[labels == 0].mean()) if (labels == 0).any() else None,
        "tpr": float(flagged[labels == 1].mean()) if (labels == 1).any() else None,
        "human_denominator": int((labels == 0).sum()),
        "bot_denominator": int((labels == 1).sum()),
    }


def build_report(model, checkpoint, sessions, device, batch_size=32) -> dict:
    config = checkpoint["args"]
    prefix_grid = checkpoint.get("prefix_grid_seconds") or list(PREFIX_GRID_S)
    threshold = float(checkpoint["validation_threshold"])
    prefix_metrics, family_metrics, coverage, predictions = {}, defaultdict(dict), {}, []
    for prefix_seconds in prefix_grid:
        prefix_sessions, records = [], []
        for session in sessions:
            data = build_prefix_session(
                {
                    "session_id": session.session_id,
                    "x": session.x,
                    "y": session.y,
                    "t": session.t_seconds * 1000.0,
                },
                label=session.label,
                prefix_seconds=prefix_seconds,
                normalize=config["normalize"],
                screen_width=config.get("screen_width"),
                screen_height=config.get("screen_height"),
            )
            if data is not None:
                prefix_sessions.append(data)
                records.append(session)
        key = f"{prefix_seconds:g}"
        if not prefix_sessions:
            coverage[key] = {"humans": 0, "bots": 0, "minimum_50_per_class_met": False}
            continue
        scores = score_prefix_sessions(model, checkpoint, prefix_sessions, device, batch_size)
        labels = np.asarray([record.label for record in records], dtype=np.int64)
        metric = binary_metrics(labels, scores)
        metric["minimum_50_per_class_met"] = (
            metric["humans"] >= MINIMUM_CLASS_SESSIONS
            and metric["bots"] >= MINIMUM_CLASS_SESSIONS
        )
        metric["at_validation_threshold"] = _threshold_rates(labels, scores, threshold)
        prefix_metrics[key] = metric
        coverage[key] = {
            "humans": metric["humans"],
            "bots": metric["bots"],
            "minimum_50_per_class_met": metric["minimum_50_per_class_met"],
        }
        families = np.asarray([record.family for record in records])
        for family in sorted(set(families.tolist()) - {"human"}):
            mask = (families == family) | (labels == 0)
            family_metrics[family][key] = binary_metrics(labels[mask], scores[mask])
        predictions.extend(
            {
                "session_id": record.session_id,
                "family": record.family,
                "label": int(record.label),
                "prefix_seconds": float(prefix_seconds),
                "p_bot": float(score),
            }
            for record, score in zip(records, scores)
        )
    return {
        "model": "MIM-Net (prefix-consistent features)",
        "evaluation_note": (
            "Official Phase-1 test annotations; not used for model, threshold, "
            "or calibration selection. Family metrics compare that bot family "
            "against all evaluated humans."
        ),
        "validation_threshold": threshold,
        "sessions_loaded": len(sessions),
        "prefix_coverage": coverage,
        "prefix_metrics": prefix_metrics,
        "family_metrics_vs_all_humans": dict(family_metrics),
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--annotation_groups",
        nargs="+",
        default=["humans_and_moderate_bots", "humans_and_advanced_bots"],
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, model = load_checkpoint(args.checkpoint, device)
    if not checkpoint.get("prefix_training"):
        raise ValueError(
            "Checkpoint was not trained with --prefix_training; its features "
            "are not prefix-consistent"
        )
    sessions = load_phase1_sessions(args.data_root, args.annotation_groups, split="test")
    split = checkpoint["split"]
    seen = set(split.get("train_parent_session_ids", [])) | set(
        split.get("validation_parent_session_ids", [])
    )
    overlap = {session.session_id for session in sessions} & seen
    if overlap:
        raise ValueError(
            f"{len(overlap)} official test sessions overlap the training/validation manifest"
        )

    report = build_report(model, checkpoint, sessions, device, args.batch_size)
    report["checkpoint"] = str(args.checkpoint)
    report["annotation_groups"] = args.annotation_groups
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(
        {key: value for key, value in report.items() if key != "predictions"}, indent=2,
    ))
    print(f"Saved MIM-Net prefix evaluation report to {args.out}")


if __name__ == "__main__":
    main()
