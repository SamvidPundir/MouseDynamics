"""Fit a Balabit-human-only anomaly baseline and score external domains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.balabit_loader import load_balabit_sessions
from dataset.db_gan_loader import load_db_gan_sessions
from preprocessing.track_a_features import SessionData, load_labeled_sessions


def summarize_session(session: SessionData) -> np.ndarray:
    percentiles = np.quantile(session.features, [0.1, 0.5, 0.9], axis=0).reshape(-1)
    return np.concatenate(
        [session.features.mean(axis=0), session.features.std(axis=0), percentiles, session.aux]
    ).astype(np.float64)


def split_balabit_accounts(
    sessions: list[SessionData],
    seed: int,
) -> tuple[list[SessionData], list[SessionData]]:
    grouped: dict[str, list[SessionData]] = {}
    for session in sessions:
        parts = session.session_id.split("/")
        if len(parts) != 3 or parts[0] != "balabit":
            raise ValueError(f"Unexpected Balabit session ID: {session.session_id}")
        grouped.setdefault(parts[1], []).append(session)
    users = sorted(grouped)
    if len(users) < 2:
        raise ValueError("At least two Balabit accounts are required for grouped calibration")
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    calibration_count = max(1, round(len(users) * 0.2))
    calibration_users = set(users[:calibration_count])
    train = [session for user in users if user not in calibration_users for session in grouped[user]]
    calibration = [session for user in users if user in calibration_users for session in grouped[user]]
    return train, calibration


def summarize_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    positive_label: str = "proxy_positive",
) -> dict:
    predictions = scores >= threshold
    output = {
        "sessions": int(len(labels)),
        "threshold": float(threshold),
        "flag_rate": float(predictions.mean()) if len(predictions) else None,
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predictions))
            if len(np.unique(labels)) == 2 else None
        ),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "pr_auc": float(average_precision_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "confusion_matrix_labels": ["human", positive_label],
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
    return output


def score_sessions(
    sessions: list[SessionData],
    detector: IsolationForest,
) -> np.ndarray:
    if not sessions:
        raise ValueError("Cannot score an empty session collection")
    return -detector.score_samples(np.stack([summarize_session(session) for session in sessions]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balabit_train_dir", type=Path, required=True)
    parser.add_argument(
        "--balabit_test_dir",
        type=Path,
        required=True,
        help="Balabit test_files treated as human-generated trajectories; challenge labels are ignored",
    )
    parser.add_argument("--synthetic_bot_dir", type=Path, required=True, help="DB_GAN root with raw/ and neuromotor/")
    parser.add_argument("--web_human_dir", type=Path, default=None, help="Optional held-out Web Bot Detection human JSON directory")
    parser.add_argument("--web_bot_dir", type=Path, default=None, help="Optional held-out real web-bot JSON directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.web_human_dir is None) != (args.web_bot_dir is None):
        parser.error("--web_human_dir and --web_bot_dir must be provided together")

    train_sessions = load_balabit_sessions(args.balabit_train_dir, label=0, normalize="session")
    train_sessions, calibration_sessions = split_balabit_accounts(train_sessions, args.seed)
    detector = IsolationForest(n_estimators=300, contamination="auto", random_state=args.seed)
    detector.fit(np.stack([summarize_session(session) for session in train_sessions]))

    calibration_scores = score_sessions(calibration_sessions, detector)
    threshold = float(np.quantile(calibration_scores, 0.95))
    balabit_test_sessions = load_balabit_sessions(args.balabit_test_dir, label=0, normalize="session")
    balabit_scores = score_sessions(balabit_test_sessions, detector)
    dbgan_sessions = load_db_gan_sessions(
        args.synthetic_bot_dir / "raw",
        args.synthetic_bot_dir / "neuromotor",
        label=1,
        normalize="session",
    )
    dbgan_scores = score_sessions(dbgan_sessions, detector)

    domains = {
        "balabit_test_human_only": {
            "sessions": len(balabit_test_sessions),
            "flagged": int(np.sum(balabit_scores >= threshold)),
            "flag_rate": float(np.mean(balabit_scores >= threshold)),
            "mean_anomaly_score": float(np.mean(balabit_scores)),
        },
        "balabit_human_vs_dbgan_synthetic_proxy": summarize_metrics(
            np.concatenate([np.zeros(len(balabit_scores), dtype=int), np.ones(len(dbgan_scores), dtype=int)]),
            np.concatenate([balabit_scores, dbgan_scores]),
            threshold,
        ),
    }
    if args.web_human_dir is not None and args.web_bot_dir is not None:
        web_sessions = load_labeled_sessions(
            args.web_human_dir,
            args.web_bot_dir,
            normalize="session",
        )
        web_humans = [session for session in web_sessions if session.label == 0]
        web_bots = [session for session in web_sessions if session.label == 1]
        if not web_humans or not web_bots:
            raise ValueError("Held-out Web Bot Detection evaluation requires both classes")
        web_human_scores = score_sessions(web_humans, detector)
        web_bot_scores = score_sessions(web_bots, detector)
        domains["web_bot_detection_real_human_vs_bot"] = summarize_metrics(
            np.concatenate([np.zeros(len(web_human_scores), dtype=int), np.ones(len(web_bot_scores), dtype=int)]),
            np.concatenate([web_human_scores, web_bot_scores]),
            threshold,
            positive_label="web_bot",
        )

    report = {
        "detector": "IsolationForest on per-session engineered-feature summaries",
        "positive_score": "higher means more anomalous than Balabit training humans",
        "balabit_split": {
            "training_sessions": len(train_sessions),
            "calibration_sessions": len(calibration_sessions),
            "calibration_accounts": sorted({
                session.session_id.split("/")[1] for session in calibration_sessions
            }),
            "calibration_threshold_95th_percentile": threshold,
            "test_sessions": len(balabit_test_sessions),
            "challenge_labels_used": False,
        },
        "dbgan_semantics": "synthetic proxy-positive only; not validated real-bot recall",
        "domains": domains,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
