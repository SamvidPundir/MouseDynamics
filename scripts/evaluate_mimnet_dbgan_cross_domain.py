"""Evaluate a MIM-Net checkpoint on real humans and DB_GAN synthetic bots."""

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
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dataset import FeatureStats, MouseWindowDataset, RawCoordinateStats
from dataset.balabit_loader import load_balabit_sessions
from dataset.db_gan_loader import load_db_gan_sessions
from features.trajectory_features import clean_session, parse_session_file
from model.mim_net import MIMNet
from preprocessing.track_a_features import build_track_a_features


def session_probability(
    model: MIMNet,
    session_data,
    feature_stats: FeatureStats,
    raw_stats: RawCoordinateStats,
    window_len: int,
    device: torch.device,
) -> float:
    dataset = MouseWindowDataset(
        [session_data],
        feature_stats,
        window_len=window_len,
        stride=window_len,
        raw_stats=raw_stats,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    probabilities: list[float] = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch["raw"].to(device),
                batch["features"].to(device),
                batch["dt_cum"].to(device),
                batch["padding_mask"].to(device),
                batch["aux"].to(device),
            )
            probabilities.extend(torch.sigmoid(output["logits"]).cpu().tolist())
    if not probabilities:
        raise ValueError("Session produced no windows")
    return float(np.mean(probabilities))


def metric_block(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    positive_label: str = "bot",
) -> dict:
    predictions = (scores >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "pr_auc": float(average_precision_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "confusion_matrix_labels": ["human", positive_label],
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def score_json_directory(
    directory: Path,
    label: int,
    domain: str,
    model: MIMNet,
    feature_stats: FeatureStats,
    raw_stats: RawCoordinateStats,
    config: dict,
    device: torch.device,
    records: list[dict],
    skipped: dict[str, str],
) -> None:
    for session_path in sorted(directory.glob("*.json")):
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
                raise ValueError("too few usable points")
            score_session_data(
                session_data, label, domain, model, feature_stats, raw_stats,
                config, device, records,
            )
        except Exception as error:
            skipped[session_path.stem] = str(error)


def score_session_data(
    session_data,
    label: int,
    domain: str,
    model: MIMNet,
    feature_stats: FeatureStats,
    raw_stats: RawCoordinateStats,
    config: dict,
    device: torch.device,
    records: list[dict],
) -> None:
    probability = session_probability(
        model, session_data, feature_stats, raw_stats,
        config["window_len"], device,
    )
    records.append({
        "session_id": session_data.session_id,
        "domain": domain,
        "true_label": label,
        "p_bot": probability,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    human_source = parser.add_mutually_exclusive_group(required=True)
    human_source.add_argument("--human_dir", type=Path, help="Directory of human JSON sessions")
    human_source.add_argument(
        "--balabit_human_dir",
        type=Path,
        help="Balabit human trajectory directory, e.g. data/Balabit/test_files",
    )
    bot_source = parser.add_mutually_exclusive_group(required=True)
    bot_source.add_argument("--bot_dir", type=Path, help="Directory of labeled bot JSON sessions")
    bot_source.add_argument("--synthetic_bot_dir", type=Path, help="DB_GAN root containing raw/ and neuromotor/")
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

    records: list[dict] = []
    skipped: dict[str, str] = {}
    if args.human_dir is not None:
        score_json_directory(
            args.human_dir, 0, "real_human", model, feature_stats, raw_stats,
            config, device, records, skipped,
        )
        human_source_name = str(args.human_dir)
    else:
        balabit_sessions = load_balabit_sessions(
            args.balabit_human_dir,
            label=0,
            normalize=config["normalize"],
            screen_width=config.get("screen_width"),
            screen_height=config.get("screen_height"),
        )
        for session_data in balabit_sessions:
            score_session_data(
                session_data, 0, "balabit_human", model, feature_stats, raw_stats,
                config, device, records,
            )
        human_source_name = str(args.balabit_human_dir)

    if args.bot_dir is not None:
        score_json_directory(
            args.bot_dir, 1, "held_out_bot", model, feature_stats, raw_stats,
            config, device, records, skipped,
        )
        evaluation_domain = "human sessions vs held-out bot sessions"
    else:
        synthetic_sessions = load_db_gan_sessions(
            args.synthetic_bot_dir / "raw",
            args.synthetic_bot_dir / "neuromotor",
            label=1,
            normalize=config["normalize"],
            screen_width=config.get("screen_width"),
            screen_height=config.get("screen_height"),
        )
        split_info = checkpoint.get("split", {})
        held_out_ids = split_info.get("synthetic_test_session_ids")
        if held_out_ids is not None:
            sessions_by_id = {session.session_id: session for session in synthetic_sessions}
            missing_ids = sorted(set(held_out_ids) - sessions_by_id.keys())
            if missing_ids:
                raise ValueError(
                    f"Checkpoint held-out DB_GAN sessions are missing from "
                    f"{args.synthetic_bot_dir}: {missing_ids[:5]}"
                )
            synthetic_sessions = [sessions_by_id[session_id] for session_id in held_out_ids]
            if not synthetic_sessions:
                raise ValueError("Checkpoint records no held-out DB_GAN sessions")
        for session_data in synthetic_sessions:
            try:
                score_session_data(
                    session_data, 1, "dbgan_synthetic_bot", model, feature_stats,
                    raw_stats, config, device, records,
                )
            except Exception as error:
                skipped[session_data.session_id] = str(error)
        evaluation_domain = f"human sessions from {human_source_name} vs DB_GAN synthetic bots"

    if not records:
        raise RuntimeError("No sessions produced predictions")

    labels = np.array([record["true_label"] for record in records], dtype=int)
    scores = np.array([record["p_bot"] for record in records], dtype=float)
    validation_threshold = checkpoint.get("validation_threshold")
    positive_label = "dbgan_synthetic_proxy" if args.synthetic_bot_dir is not None else "web_bot"
    metrics = {
        "at_0_5": metric_block(labels, scores, 0.5, positive_label),
        "at_validation_threshold": (
            metric_block(labels, scores, float(validation_threshold), positive_label)
            if validation_threshold is not None else None
        ),
    }
    report = {
        "model": "MIM-Net",
        "checkpoint": str(args.checkpoint),
        "training_sources": {
            "human_dir": config.get("human_dir"),
            "balabit_human_dir": config.get("balabit_human_dir"),
            "bot_dir": config.get("bot_dir"),
            "use_aux": checkpoint["model_config"].get("use_aux", True),
        },
        "evaluation_domain": evaluation_domain,
        "thresholds": {
            "fixed": 0.5,
            "validation_selected": validation_threshold,
        },
        "evaluated_sessions": len(records),
        "evaluated_humans": int(np.sum(labels == 0)),
        "evaluated_positive_sessions": int(np.sum(labels == 1)),
        "positive_class": (
            "dbgan_synthetic_proxy" if args.synthetic_bot_dir is not None else "web_bot"
        ),
        "positive_label_semantics": (
            "DB_GAN synthetic trajectories are proxy-positive; results do not establish "
            "recall on real web bots."
            if args.synthetic_bot_dir is not None else "held-out labeled bot sessions"
        ),
        "synthetic_evaluation_split": (
            "checkpoint-recorded held-out DB_GAN sessions"
            if args.synthetic_bot_dir is not None
            and checkpoint.get("split", {}).get("synthetic_test_session_ids") is not None
            else "full DB_GAN directory; checkpoint has no recorded synthetic holdout"
            if args.synthetic_bot_dir is not None
            else None
        ),
        "skipped_sessions": skipped,
        "metrics": metrics,
        "predictions": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2))
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
