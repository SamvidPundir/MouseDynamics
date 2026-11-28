"""Evaluate a trained checkpoint on the official phase1 test annotation list."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dataset import FeatureStats
from model.model import TrajectoryTransformer
from predict import make_window_batches
from preprocessing.track_a_features import AUX_NAMES, FEATURE_NAMES, build_track_a_features
from features.trajectory_features import clean_session, parse_session_file


def read_annotations(path: Path, bot_label: str) -> dict[str, int]:
    label_to_id = {"human": 0, bot_label: 1}
    annotations: dict[str, int] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or parts[1] not in label_to_id:
            raise ValueError(f"Invalid annotation at {path}:{line_number}: {line!r}")
        session_id, label = parts
        if session_id in annotations:
            raise ValueError(f"Duplicate session ID {session_id!r} in {path}")
        annotations[session_id] = label_to_id[label]
    return annotations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test_dir", type=Path, required=True, help="Staged official test directory")
    parser.add_argument("--annotations", type=Path, required=True, help="Official test annotation file")
    parser.add_argument("--bot_label", required=True, help="Bot label used in the annotation file")
    parser.add_argument("--out", type=Path, required=True, help="JSON report path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["args"]
    stats = FeatureStats(
        mean=checkpoint["feature_stats"]["mean"],
        std=checkpoint["feature_stats"]["std"],
        aux_mean=checkpoint["feature_stats"]["aux_mean"],
        aux_std=checkpoint["feature_stats"]["aux_std"],
    )
    model = TrajectoryTransformer(
        n_features=len(FEATURE_NAMES),
        aux_dim=len(AUX_NAMES),
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"],
        dim_feedforward=config["dim_feedforward"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    labels = read_annotations(args.annotations, args.bot_label)
    predictions: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for session_id, label in labels.items():
        class_dir = "human" if label == 0 else "bot"
        session_path = args.test_dir / class_dir / f"{session_id}.json"
        if not session_path.is_file():
            skipped[session_id] = f"missing staged file: {session_path}"
            continue
        try:
            session = clean_session(parse_session_file(session_path))
            session_data = build_track_a_features(
                session,
                label=label,
                normalize=config["normalize"],
                screen_width=config.get("screen_width"),
                screen_height=config.get("screen_height"),
            )
            if session_data is None:
                skipped[session_id] = "too few usable points"
                continue
            features, dt_cum, padding_mask, aux = make_window_batches(
                session_data.features,
                session_data.dt_raw,
                session_data.aux,
                stats,
                config["window_len"],
            )
            with torch.no_grad():
                logits = model(
                    features.to(device),
                    dt_cum.to(device),
                    padding_mask.to(device),
                    aux.to(device),
                )
                probability = float(torch.sigmoid(logits).mean().cpu())
            predictions[session_id] = {
                "true_label": "bot" if label else "human",
                "p_bot": probability,
                "predicted_label": "bot" if probability >= 0.5 else "human",
            }
        except Exception as error:
            skipped[session_id] = str(error)

    if not predictions:
        raise RuntimeError("No annotated test sessions could be evaluated")

    y_true = np.array([labels[session_id] for session_id in predictions])
    y_score = np.array([predictions[session_id]["p_bot"] for session_id in predictions])
    y_pred = (y_score >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else None,
        "pr_auc": float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix_labels": ["human", "bot"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "bot_label": args.bot_label,
        "evaluated_sessions": len(predictions),
        "evaluated_humans": int(np.sum(y_true == 0)),
        "evaluated_bots": int(np.sum(y_true == 1)),
        "skipped_sessions": len(skipped),
    }
    report = {"metrics": metrics, "predictions": predictions, "skipped": skipped}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved per-session evaluation to {args.out}")


if __name__ == "__main__":
    main()