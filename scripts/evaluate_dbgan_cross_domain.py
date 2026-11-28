"""Evaluate a trained checkpoint on real human holdout sessions plus unseen DB_GAN synthetic bot sessions."""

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
from dataset.db_gan_loader import load_db_gan_sessions
from model.model import TrajectoryTransformer
from predict import make_window_batches
from preprocessing.track_a_features import AUX_NAMES, FEATURE_NAMES, build_track_a_features
from features.trajectory_features import clean_session, parse_session_file


def score_session(model, stats, cfg, session_path: Path, true_label: int) -> dict | None:
    try:
        session = clean_session(parse_session_file(session_path))
        session_data = build_track_a_features(
            session,
            label=true_label,
            normalize=cfg["normalize"],
            screen_width=cfg.get("screen_width"),
            screen_height=cfg.get("screen_height"),
        )
        if session_data is None:
            return None

        feats, dts, masks, aux = make_window_batches(
            session_data.features,
            session_data.dt_raw,
            session_data.aux,
            stats,
            cfg["window_len"],
        )
        with torch.no_grad():
            logits = model(feats, dts, masks, aux)
            prob = float(torch.sigmoid(logits).mean().cpu().item())

        return {
            "session_id": session_data.session_id,
            "true_label": int(true_label),
            "p_bot": prob,
            "predicted_label": "bot" if prob >= 0.5 else "human",
        }
    except Exception:
        return None


def score_synthetic(model, stats, cfg, synthetic_root: Path) -> list[dict]:
    sessions = load_db_gan_sessions(
        synthetic_root / "raw",
        synthetic_root / "neuromotor",
        label=1,
        normalize=cfg["normalize"],
        screen_width=cfg.get("screen_width"),
        screen_height=cfg.get("screen_height"),
    )
    records: list[dict] = []
    for sd in sessions:
        feats, dts, masks, aux = make_window_batches(
            sd.features,
            sd.dt_raw,
            sd.aux,
            stats,
            cfg["window_len"],
        )
        with torch.no_grad():
            logits = model(feats, dts, masks, aux)
            prob = float(torch.sigmoid(logits).mean().cpu().item())

        records.append(
            {
                "session_id": sd.session_id,
                "true_label": 1,
                "p_bot": prob,
                "predicted_label": "bot" if prob >= 0.5 else "human",
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--human_dir", type=Path, required=True, help="Directory of real human session JSON files")
    parser.add_argument("--synthetic_bot_dir", type=Path, required=True, help="DB_GAN root containing raw/ and neuromotor/")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["args"]
    stats = FeatureStats(
        mean=checkpoint["feature_stats"]["mean"],
        std=checkpoint["feature_stats"]["std"],
        aux_mean=checkpoint["feature_stats"]["aux_mean"],
        aux_std=checkpoint["feature_stats"]["aux_std"],
    )

    model = TrajectoryTransformer(
        n_features=len(FEATURE_NAMES),
        aux_dim=len(AUX_NAMES),
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    records: list[dict] = []
    for session_path in sorted(args.human_dir.glob("*.json")):
        rec = score_session(model, stats, cfg, session_path, true_label=0)
        if rec is not None:
            records.append(rec)

    synthetic_records = score_synthetic(model, stats, cfg, args.synthetic_bot_dir)
    records.extend(synthetic_records)

    if not records:
        raise RuntimeError("No sessions produced predictions")

    y_true = np.array([r["true_label"] for r in records], dtype=int)
    y_score = np.array([r["p_bot"] for r in records], dtype=float)
    y_pred = (y_score >= 0.5).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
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
        "evaluated_sessions": int(len(records)),
        "evaluated_humans": int(np.sum(y_true == 0)),
        "evaluated_bots": int(np.sum(y_true == 1)),
    }

    report = {"metrics": metrics, "predictions": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
