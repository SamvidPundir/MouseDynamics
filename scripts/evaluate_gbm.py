from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gbm_pipeline import (
    load_delbot_sessions,
    load_phase1_sessions,
    make_feature_table,
)
from model.gbm_model import predict
from mope.calibration import binary_metrics


MINIMUM_CLASS_SESSIONS = 50


def build_report(model, metadata: dict, sessions, target: str) -> dict:
    table = make_feature_table(sessions)
    if table.empty:
        raise ValueError(f"No eligible {target} sessions have usable prefix features")
    if metadata.get("task_column"):
        from scripts.train_multitask_gbm import add_task_column

        table = add_task_column(table)
    probabilities = predict(model, table, metadata["feature_columns"])
    table = table.copy()
    table["p_bot"] = probabilities

    metrics_by_prefix = {}
    coverage_by_prefix = {}
    source_metrics = {}
    family_metrics = {}
    predictions = []
    for prefix in metadata["prefix_grid_seconds"]:
        rows = table[table["prefix_seconds"] == prefix]
        if rows.empty:
            coverage_by_prefix[str(prefix)] = {
                "humans": 0,
                "bots": 0,
                "minimum_50_per_class_met": False,
            }
            continue
        metric = binary_metrics(
            rows["label"].to_numpy(dtype=np.int64),
            rows["p_bot"].to_numpy(dtype=np.float64),
        )
        metric["minimum_50_per_class_met"] = (
            metric["humans"] >= MINIMUM_CLASS_SESSIONS
            and metric["bots"] >= MINIMUM_CLASS_SESSIONS
        )
        threshold = metadata.get("oof_balanced_threshold")
        if threshold is not None:
            labels = rows["label"].to_numpy(dtype=np.int64)
            flagged = rows["p_bot"].to_numpy(dtype=np.float64) >= threshold
            metric["oof_threshold"] = float(threshold)
            metric["fpr_at_oof_threshold"] = (
                float(flagged[labels == 0].mean()) if (labels == 0).any() else None
            )
            metric["tpr_at_oof_threshold"] = (
                float(flagged[labels == 1].mean()) if (labels == 1).any() else None
            )
        metrics_by_prefix[str(prefix)] = metric
        coverage_by_prefix[str(prefix)] = {
            "humans": metric["humans"],
            "bots": metric["bots"],
            "minimum_50_per_class_met": metric["minimum_50_per_class_met"],
        }

        for field, destination in (
            ("source", source_metrics),
            ("family", family_metrics),
        ):
            for group_name, group_rows in rows.groupby(field, sort=True):
                group_metric = binary_metrics(
                    group_rows["label"].to_numpy(dtype=np.int64),
                    group_rows["p_bot"].to_numpy(dtype=np.float64),
                )
                destination.setdefault(str(group_name), {})[str(prefix)] = group_metric

        predictions.extend(
            {
                "session_id": row.session_id,
                "source": row.source,
                "family": row.family,
                "label": int(row.label),
                "prefix_seconds": float(row.prefix_seconds),
                "p_bot": float(row.p_bot),
                "prediction_at_0_5": int(row.p_bot >= 0.5),
            }
            for row in rows.itertuples(index=False)
        )

    return {
        "model_type": metadata["model_type"],
        "model_file": metadata["model_file"],
        "target": target,
        "evaluation_note": (
            "Threshold is fixed at p_bot >= 0.5. Test labels are not used to "
            "select a threshold or model. DELBOT results are a separate "
            "synthetic circle-task domain and are not deployment FPR estimates."
            if target == "delbot"
            else "Official Phase-1 test annotations; do not use for tuning."
        ),
        "sessions_loaded": len(sessions),
        "human_sessions_loaded": sum(session.label == 0 for session in sessions),
        "bot_sessions_loaded": sum(session.label == 1 for session in sessions),
        "prefix_coverage": coverage_by_prefix,
        "prefix_metrics": metrics_by_prefix,
        "source_metrics": source_metrics,
        "family_metrics": family_metrics,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved LightGBM mouse bot detector"
    )
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--target", choices=("phase1", "delbot"), required=True)
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--annotation_groups",
        nargs="+",
        default=["humans_and_moderate_bots", "humans_and_advanced_bots"],
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    metadata_path = args.model_dir / "metadata.json"
    model_path = args.model_dir / "gbm_model.txt"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"GBM metadata not found: {metadata_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"GBM model not found: {model_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if args.target == "phase1":
        sessions = load_phase1_sessions(
            args.data_root,
            args.annotation_groups,
            split="test",
        )
        session_ids = {session.session_id for session in sessions}
        if session_ids & set(metadata["training_session_ids"]):
            raise ValueError(
                "Official Phase-1 test session IDs overlap the training manifest"
            )
        if session_ids & set(metadata["validation_session_ids"]):
            raise ValueError(
                "Official Phase-1 test session IDs overlap the validation manifest"
            )
    else:
        sessions = load_delbot_sessions(args.archive)

    import lightgbm as lgb

    model = lgb.Booster(model_file=str(model_path))
    report = build_report(model, metadata, sessions, args.target)
    report["annotation_groups"] = (
        args.annotation_groups if args.target == "phase1" else None
    )
    report["archive"] = str(args.archive) if args.target == "delbot" else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        key: value for key, value in report.items() if key != "predictions"
    }, indent=2))
    print(f"Saved GBM evaluation report to {args.out}")


if __name__ == "__main__":
    main()
