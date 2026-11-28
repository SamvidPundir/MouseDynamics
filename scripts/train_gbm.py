from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gbm_pipeline import load_phase1_sessions, make_feature_table
from mope.calibration import binary_metrics
from model.gbm_model import (
    EARLY_STOPPING_ROUNDS,
    FEATURE_COLUMNS,
    LIGHTGBM_DEFAULT_PARAMS,
    PREFIX_GRID_S,
    predict,
    train_lightgbm,
)


def _session_weights(table):
    session_labels = table[["session_id", "label"]].drop_duplicates()
    session_counts = Counter(session_labels["label"].astype(int))
    rows_per_session = table.groupby("session_id")["session_id"].transform("size")
    session_count_by_row = table["label"].map(
        {label: count for label, count in session_counts.items()}
    )
    weights = 1.0 / (session_count_by_row.to_numpy() * rows_per_session.to_numpy())
    return weights.astype(np.float64)


def _cv_folds(sessions, n_folds: int, seed: int):
    """Session-level stratified K-fold over ORIGINAL sessions.

    Folds are assigned before any prefix rows are generated, so every prefix
    of a session lands in exactly one validation fold. Strata are the
    class/family pairs reported by the loader.
    """
    if n_folds < 2:
        raise ValueError("cv_folds must be at least 2")
    ids = np.asarray([session.session_id for session in sessions], dtype=object)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Session IDs must be unique before cross-validation")
    strata = np.asarray(
        [f"{session.label}:{session.family}" for session in sessions],
        dtype=object,
    )
    counts = Counter(strata.tolist())
    if any(count < n_folds for count in counts.values()):
        raise ValueError(
            f"Every class/family stratum needs at least {n_folds} sessions; "
            f"got {dict(counts)}"
        )
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for train_index, valid_index in splitter.split(ids, strata):
        train_ids = set(ids[train_index].tolist())
        valid_ids = set(ids[valid_index].tolist())
        if train_ids & valid_ids:
            raise RuntimeError("Session IDs leaked between CV training and validation")
        folds.append((train_ids, valid_ids))
    covered = set().union(*(valid for _, valid in folds))
    if covered != set(ids.tolist()):
        raise RuntimeError("CV validation folds do not cover every session exactly once")
    return folds


def _balanced_threshold(labels, scores) -> float:
    """Threshold maximizing balanced accuracy (ties -> closest to 0.5)."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Threshold selection requires both classes")
    candidates = np.unique(np.concatenate(([0.5], scores)))

    def balanced_accuracy(threshold):
        predicted = scores >= threshold
        return 0.5 * (
            np.mean(~predicted[labels == 0]) + np.mean(predicted[labels == 1])
        )

    return float(max(
        candidates,
        key=lambda threshold: (balanced_accuracy(threshold), -abs(threshold - 0.5)),
    ))


def _metrics_by_prefix(table, probabilities):
    result = {}
    evaluated = table[["session_id", "family", "source", "label", "prefix_seconds"]].copy()
    evaluated["p_bot"] = probabilities
    for prefix in PREFIX_GRID_S:
        rows = evaluated[evaluated["prefix_seconds"] == prefix]
        if not len(rows):
            continue
        metric = binary_metrics(
            rows["label"].to_numpy(dtype=np.int64),
            rows["p_bot"].to_numpy(dtype=np.float64),
        )
        metric["minimum_50_per_class_met"] = (
            metric["humans"] >= 50 and metric["bots"] >= 50
        )
        result[str(prefix)] = metric
    return result


def _class_counts(sessions):
    return {
        "sessions": len(sessions),
        "humans": sum(session.label == 0 for session in sessions),
        "bots": sum(session.label == 1 for session in sessions),
        "families": dict(sorted(Counter(
            session.family for session in sessions
        ).items())),
    }


def _parse_expected_counts(text: str) -> dict[str, int]:
    if not text:
        return {}
    expected = {}
    for item in text.split(","):
        name, count = item.split("=")
        expected[name.strip()] = int(count)
    return expected


def run_cross_validation(sessions, n_folds: int, num_boost_round: int, seed: int):
    """Per-fold early-stopped fits; returns fold reports and OOF predictions."""
    folds = _cv_folds(sessions, n_folds, seed)
    fold_reports = []
    oof_frames = []
    for fold_index, (train_ids, valid_ids) in enumerate(folds):
        train_sessions = [s for s in sessions if s.session_id in train_ids]
        valid_sessions = [s for s in sessions if s.session_id in valid_ids]
        train_table = make_feature_table(train_sessions)
        valid_table = make_feature_table(valid_sessions)
        if set(train_table["session_id"]) & set(valid_table["session_id"]):
            raise RuntimeError("Prefix rows leaked across a CV fold boundary")
        fold_model, feature_columns = train_lightgbm(
            train_table,
            feature_columns=FEATURE_COLUMNS,
            monotone=None,
            num_boost_round=num_boost_round,
            valid_table=valid_table,
            sample_weight=_session_weights(train_table),
            valid_sample_weight=_session_weights(valid_table),
            seed=seed,
        )
        best_iteration = int(fold_model.best_iteration or fold_model.current_iteration())
        probabilities = predict(fold_model, valid_table, feature_columns)
        oof = valid_table[
            ["session_id", "family", "source", "label", "prefix_seconds"]
        ].copy()
        oof["p_bot"] = probabilities
        oof["fold"] = fold_index
        oof_frames.append(oof)
        fold_reports.append({
            "fold": fold_index,
            "best_iteration": best_iteration,
            "best_score": {
                name: {metric: float(value) for metric, value in scores.items()}
                for name, scores in fold_model.best_score.items()
            },
            "training_sessions": _class_counts(train_sessions),
            "validation_sessions": _class_counts(valid_sessions),
            "validation_session_ids": sorted(valid_ids),
            "validation_metrics_by_prefix": _metrics_by_prefix(valid_table, probabilities),
        })
        print(
            f"fold {fold_index}: best_iteration={best_iteration} "
            f"valid={fold_reports[-1]['best_score'].get('valid')}",
            flush=True,
        )
    return fold_reports, pd.concat(oof_frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a leakage-aware LightGBM mouse bot detector with "
            "session-level stratified K-fold model selection"
        )
    )
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--annotation_groups",
        nargs="+",
        default=["humans_and_moderate_bots", "humans_and_advanced_bots"],
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--num_boost_round", type=int, default=600)
    parser.add_argument(
        "--expected_family_counts",
        default="human=35,moderate_bot=35,advanced_bot=35",
        help="Comma-separated family=count assertions on the loaded sessions; '' skips",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sessions = load_phase1_sessions(
        args.data_root,
        args.annotation_groups,
        split="train",
    )
    all_counts = _class_counts(sessions)
    print(f"Loaded Phase-1 training sessions: {json.dumps(all_counts)}", flush=True)
    expected = _parse_expected_counts(args.expected_family_counts)
    if expected and all_counts["families"] != expected:
        raise ValueError(
            f"Loader family counts {all_counts['families']} differ from expected {expected}"
        )

    fold_reports, oof_table = run_cross_validation(
        sessions, args.cv_folds, args.num_boost_round, args.seed,
    )
    oof_metrics = _metrics_by_prefix(oof_table, oof_table["p_bot"].to_numpy())
    oof_threshold = _balanced_threshold(oof_table["label"], oof_table["p_bot"])
    fold_iterations = [report["best_iteration"] for report in fold_reports]
    final_rounds = max(1, int(round(float(np.median(fold_iterations)))))
    print(f"Fold best iterations {fold_iterations}; refitting with {final_rounds} rounds")

    full_table = make_feature_table(sessions)
    model, feature_columns = train_lightgbm(
        full_table,
        feature_columns=FEATURE_COLUMNS,
        monotone=None,
        num_boost_round=final_rounds,
        valid_table=None,
        sample_weight=_session_weights(full_table),
        seed=args.seed,
    )

    output_dir = args.out_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "gbm_model.txt"
    model.save_model(str(model_path))
    (output_dir / "oof_predictions.csv").write_text(
        oof_table.to_csv(index=False), encoding="utf-8",
    )
    importance = {
        name: int(value)
        for name, value in zip(
            feature_columns,
            model.feature_importance(importance_type="gain"),
        )
    }
    metadata = {
        "model_type": "LightGBM binary classifier",
        "model_file": model_path.name,
        "feature_columns": feature_columns,
        "prefix_grid_seconds": list(PREFIX_GRID_S),
        "annotation_groups": args.annotation_groups,
        "source_split": "Phase-1 official train annotations only",
        "model_selection": (
            f"{args.cv_folds}-fold session-level stratified CV (strata = "
            "class/family); final rounds = median fold best iteration; "
            "refit on all training sessions without early stopping"
        ),
        "cv_folds": args.cv_folds,
        "seed": args.seed,
        "fold_best_iterations": fold_iterations,
        "best_iteration": final_rounds,
        "num_boost_round_requested": args.num_boost_round,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "early_stopping_metric": "binary_logloss (first_metric_only)",
        "training_parameters": {
            **LIGHTGBM_DEFAULT_PARAMS,
            "monotone_constraints": [0] * len(feature_columns),
            "seed": args.seed,
            "feature_fraction_seed": args.seed,
            "bagging_seed": args.seed,
            "data_random_seed": args.seed,
        },
        "training_sessions": all_counts,
        "training_prefix_rows": len(full_table),
        "training_session_ids": sorted(session.session_id for session in sessions),
        # The refit model has no separate holdout; per-fold validation
        # manifests are recorded under cv_folds_detail.
        "validation_session_ids": [],
        "cv_folds_detail": fold_reports,
        "oof_metrics_by_prefix": oof_metrics,
        "oof_balanced_threshold": oof_threshold,
        "feature_importance_gain": importance,
        "monotone_constraints": {},
        "weighting": (
            "Each session has equal total weight within its class; prefix rows "
            "within each session share that weight."
        ),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "model": str(model_path),
        "metadata": str(output_dir / "metadata.json"),
        "fold_best_iterations": fold_iterations,
        "final_rounds": final_rounds,
        "oof_balanced_threshold": oof_threshold,
        "oof_metrics_by_prefix": oof_metrics,
    }, indent=2))


if __name__ == "__main__":
    main()
