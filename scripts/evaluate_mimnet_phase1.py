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
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dataset import (
    FeatureStats,
    MouseWindowDataset,
    RawCoordinateStats,
)
from model.mim_net import MIMNet
from preprocessing.track_a_features import AUX_NAMES, FEATURE_NAMES, build_track_a_features
from features.trajectory_features import clean_session, parse_session_file
from train_mimnet import novelty_scores
from evaluate_phase1_split import read_annotations


def get_session_output(model, session_data, feature_stats, raw_stats, config, device):
    dataset = MouseWindowDataset(
        [session_data],
        feature_stats,
        window_len=config["window_len"],
        stride=config["window_len"],
        raw_stats=raw_stats,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    probabilities = []
    embeddings = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                batch["raw"].to(device),
                batch["features"].to(device),
                batch["dt_cum"].to(device),
                batch["padding_mask"].to(device),
                batch["aux"].to(device),
            )
            probabilities.extend(torch.sigmoid(outputs["logits"]).cpu().numpy().tolist())
            embeddings.extend(outputs["embedding"].cpu().numpy())
    mean_embedding = np.mean(embeddings, axis=0)
    mean_embedding /= max(float(np.linalg.norm(mean_embedding)), 1e-8)
    return float(np.mean(probabilities)), mean_embedding


def metric_block(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predictions = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0,
    )
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "pr_auc": float(average_precision_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MIM-Net on the official phase1 holdout")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--bot_label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["args"]
    feature_stats = FeatureStats(**checkpoint["feature_stats"])
    raw_stats = RawCoordinateStats(**checkpoint["raw_stats"])
    model = MIMNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    labels_by_id = read_annotations(args.annotations, args.bot_label)
    predictions = {}
    skipped = {}
    for session_id, label in labels_by_id.items():
        class_dir = "human" if label == 0 else "bot"
        session_path = args.test_dir / class_dir / f"{session_id}.json"
        if not session_path.is_file():
            skipped[session_id] = "missing staged session file"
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
            probability, embedding = get_session_output(
                model, session_data, feature_stats, raw_stats, config, device,
            )
            prediction = {
                "true_label": int(label),
                "p_bot": probability,
                "predicted_at_0_5": int(probability >= 0.5),
                "predicted_at_validation_threshold": int(
                    probability >= checkpoint["validation_threshold"]
                ),
            }
            if "novelty_model" in checkpoint and "novelty_threshold" in checkpoint:
                novelty = float(novelty_scores(embedding[None, :], checkpoint["novelty_model"])[0])
                prediction["novelty_score"] = novelty
                prediction["flagged_novel"] = novelty > checkpoint["novelty_threshold"]
            predictions[session_id] = prediction
        except Exception as error:
            skipped[session_id] = str(error)

    if not predictions:
        raise RuntimeError("No annotated test sessions could be evaluated")

    target = np.array([record["true_label"] for record in predictions.values()], dtype=int)
    scores = np.array([record["p_bot"] for record in predictions.values()], dtype=float)
    report = {
        "model": "MIM-Net",
        "metrics_at_0_5": metric_block(target, scores, 0.5),
        "metrics_at_validation_threshold": metric_block(
            target, scores, checkpoint["validation_threshold"],
        ),
        "thresholds": {
            "classification_validation_selected": float(checkpoint["validation_threshold"]),
        },
        "evaluated_sessions": len(predictions),
        "evaluated_humans": int(np.sum(target == 0)),
        "evaluated_bots": int(np.sum(target == 1)),
        "skipped_sessions": skipped,
        "predictions": predictions,
    }
    if "novelty_model" in checkpoint and "novelty_threshold" in checkpoint:
        novelty = np.array([record["novelty_score"] for record in predictions.values()], dtype=float)
        novelty_threshold = float(checkpoint["novelty_threshold"])
        report["thresholds"]["novelty_validation_calibrated_95th_percentile"] = novelty_threshold
        novelty_flags = novelty > novelty_threshold
        report["novelty_on_known_domain_test"] = {
            "flagged_sessions": int(novelty_flags.sum()),
            "total_sessions": int(len(novelty_flags)),
            "flag_rate": float(novelty_flags.mean()),
            "mean_score": float(novelty.mean()),
            "max_score": float(novelty.max()),
            "interpretation": "Known-domain holdout only; this estimates in-domain novelty false alarms, not unseen-generator detection.",
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2))
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
