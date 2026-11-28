from __future__ import annotations

import argparse
import hashlib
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
from scripts.gbm_pipeline import GBMSession, load_delbot_sessions
from model.mim_net import MIMNet
from mope.calibration import binary_metrics
from preprocessing.track_a_features import SessionData, build_prefix_session


def _read_gbm_predictions(path: Path) -> tuple[dict[tuple[str, float], dict], list[float]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("target") != "delbot":
        raise ValueError(f"{path} is not a DELBOT GBM evaluation report")
    predictions = report.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ValueError(f"{path} contains no GBM prediction rows")

    by_key: dict[tuple[str, float], dict] = {}
    prefixes = set()
    for row in predictions:
        try:
            key = (str(row["session_id"]), float(row["prefix_seconds"]))
            label = int(row["label"])
            probability = float(row["p_bot"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path} contains a malformed prediction row: {row!r}") from error
        if label not in (0, 1) or not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"{path} contains an invalid prediction row: {row!r}")
        if key in by_key:
            raise ValueError(f"{path} contains duplicate session/prefix row {key!r}")
        by_key[key] = row
        prefixes.add(key[1])
    return by_key, sorted(prefixes)


def _make_prefix_session(
    session: GBMSession,
    prefix_seconds: float,
    normalize: str,
    screen_width: float | None,
    screen_height: float | None,
) -> SessionData:
    if session.t_seconds[-1] - session.t_seconds[0] < prefix_seconds:
        raise ValueError(
            f"{session.session_id} is shorter than its GBM-eligible "
            f"{prefix_seconds:g}s prefix"
        )
    session_data = build_prefix_session(
        {
            "session_id": session.session_id,
            "x": session.x,
            "y": session.y,
            "t": session.t_seconds * 1000.0,
        },
        label=session.label,
        prefix_seconds=prefix_seconds,
        normalize=normalize,
        screen_width=screen_width,
        screen_height=screen_height,
    )
    if session_data is None:
        raise ValueError(
            f"{session.session_id} has too few events for MIM-Net at "
            f"{prefix_seconds:g}s despite being present in the GBM report"
        )
    return session_data


def _metrics_at_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    predictions = probabilities >= threshold
    humans = labels == 0
    bots = labels == 1
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(predictions == labels)),
        "balanced_accuracy": float(
            0.5 * (
                float(np.mean(~predictions[humans])) if humans.any() else 0.0
            ) + 0.5 * (
                float(np.mean(predictions[bots])) if bots.any() else 0.0
            )
        ),
        "human_fpr": (
            float(np.mean(predictions[humans])) if humans.any() else None
        ),
        "bot_tpr": (
            float(np.mean(predictions[bots])) if bots.any() else None
        ),
    }


def evaluate(
    checkpoint_path: Path,
    archive_path: Path,
    gbm_report_path: Path,
    output_path: Path,
    batch_size: int = 32,
    threads: int = 4,
) -> dict:
    if batch_size < 1 or threads < 1:
        raise ValueError("batch_size and threads must be positive")
    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["args"]
    feature_stats = FeatureStats(**checkpoint["feature_stats"])
    raw_stats = RawCoordinateStats(**checkpoint["raw_stats"])
    model = MIMNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    validation_threshold = float(checkpoint["validation_threshold"])

    gbm_rows, prefixes = _read_gbm_predictions(gbm_report_path)
    sessions = load_delbot_sessions(archive_path)
    sessions_by_id = {session.session_id: session for session in sessions}
    expected_ids = {session_id for session_id, _ in gbm_rows}
    missing_ids = expected_ids - sessions_by_id.keys()
    if missing_ids:
        raise ValueError(
            f"DELBOT archive is missing {len(missing_ids)} sessions used by "
            f"the GBM report: {sorted(missing_ids)[:5]}"
        )

    all_predictions = []
    prefix_metrics = {}
    prefix_coverage = {}
    family_metrics: dict[str, dict] = defaultdict(dict)

    for prefix_seconds in prefixes:
        expected_rows = sorted(
            (
                row for (session_id, prefix), row in gbm_rows.items()
                if prefix == prefix_seconds
            ),
            key=lambda row: row["session_id"],
        )
        prefix_sessions = []
        expected_by_id = {}
        for row in expected_rows:
            session = sessions_by_id[row["session_id"]]
            if (
                int(row["label"]) != session.label
                or row["family"] != session.family
                or row["source"] != session.source
            ):
                raise ValueError(
                    f"GBM report metadata disagrees with DELBOT session "
                    f"{session.session_id}"
                )
            data = _make_prefix_session(
                session,
                prefix_seconds,
                config["normalize"],
                config.get("screen_width"),
                config.get("screen_height"),
            )
            expected_by_id[session.session_id] = row
            prefix_sessions.append(data)

        dataset = MouseWindowDataset(
            prefix_sessions,
            feature_stats,
            window_len=int(config["window_len"]),
            stride=int(config["window_len"]),
            raw_stats=raw_stats,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        window_probabilities: dict[int, list[float]] = defaultdict(list)
        with torch.no_grad():
            for batch in loader:
                outputs = model(
                    batch["raw"].to(device),
                    batch["features"].to(device),
                    batch["dt_cum"].to(device),
                    batch["padding_mask"].to(device),
                    batch["aux"].to(device),
                )
                probabilities = torch.sigmoid(outputs["logits"]).cpu().numpy()
                for index, probability in zip(
                    batch["session_idx"].tolist(), probabilities
                ):
                    window_probabilities[int(index)].append(float(probability))

        rows = []
        for index, session_data in enumerate(prefix_sessions):
            scores = window_probabilities.get(index)
            if not scores:
                raise RuntimeError(
                    f"No MIM-Net windows were generated for {session_data.session_id}"
                )
            gbm_row = expected_by_id[session_data.group_id]
            rows.append({
                "session_id": session_data.group_id,
                "source": gbm_row["source"],
                "family": gbm_row["family"],
                "label": int(gbm_row["label"]),
                "prefix_seconds": prefix_seconds,
                "p_bot": float(np.mean(scores)),
                "gbm_p_bot": float(gbm_row["p_bot"]),
                "window_count": len(scores),
            })

        labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
        mimnet_scores = np.asarray([row["p_bot"] for row in rows], dtype=np.float64)
        gbm_scores = np.asarray([row["gbm_p_bot"] for row in rows], dtype=np.float64)
        mimnet_metrics = binary_metrics(labels, mimnet_scores)
        gbm_metrics = binary_metrics(labels, gbm_scores)
        prefix_key = str(prefix_seconds)
        session_ids = sorted(row["session_id"] for row in rows)
        prefix_metrics[prefix_key] = {
            "mimnet": mimnet_metrics,
            "gbm_same_sessions": gbm_metrics,
            "roc_auc_difference_mimnet_minus_gbm": (
                mimnet_metrics["roc_auc"] - gbm_metrics["roc_auc"]
                if mimnet_metrics["roc_auc"] is not None
                and gbm_metrics["roc_auc"] is not None else None
            ),
            "pr_auc_difference_mimnet_minus_gbm": (
                mimnet_metrics["pr_auc"] - gbm_metrics["pr_auc"]
                if mimnet_metrics["pr_auc"] is not None
                and gbm_metrics["pr_auc"] is not None else None
            ),
            "mimnet_at_validation_threshold": _metrics_at_threshold(
                labels, mimnet_scores, validation_threshold
            ),
            "matched_session_count": len(rows),
            "matched_session_ids_sha256": hashlib.sha256(
                "\n".join(session_ids).encode("utf-8")
            ).hexdigest(),
        }
        prefix_coverage[prefix_key] = {
            "humans": int(np.sum(labels == 0)),
            "bots": int(np.sum(labels == 1)),
            "exactly_matches_gbm_report": True,
        }
        for family in sorted({row["family"] for row in rows}):
            family_rows = [row for row in rows if row["family"] == family]
            family_metrics[family][prefix_key] = binary_metrics(
                np.asarray([row["label"] for row in family_rows]),
                np.asarray([row["p_bot"] for row in family_rows]),
            )
        all_predictions.extend(rows)

    report = {
        "model": "MIM-Net",
        "checkpoint": str(checkpoint_path),
        "evaluation": (
            "DELBOT-Mouse; scored only the exact session/prefix rows in the "
            "provided GBM evaluation report. MIM-Net prefixes are truncated "
            "before feature extraction; auxiliary features are recomputed "
            "from each observed prefix."
        ),
        "dataset_note": (
            "DELBOT bot trajectories are synthetic circle-task data, not a "
            "deployment-population bot/FPR estimate."
        ),
        "gbm_report": str(gbm_report_path),
        "archive": str(archive_path),
        "total_delbot_sessions_loaded": len(sessions),
        "matched_gbm_prediction_rows": len(all_predictions),
        "thresholds": {
            "fixed_0_5": 0.5,
            "checkpoint_validation_selected": validation_threshold,
        },
        "prefix_coverage": prefix_coverage,
        "prefix_metrics_and_gbm_comparison": prefix_metrics,
        "family_metrics": dict(family_metrics),
        "predictions": all_predictions,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MIM-Net on the exact DELBOT prefixes scored by GBM"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gbm_report", type=Path, required=True)
    parser.add_argument(
        "--archive",
        type=Path,
        default=PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = evaluate(
        args.checkpoint,
        args.archive,
        args.gbm_report,
        args.out,
        args.batch_size,
        args.threads,
    )
    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "predictions"
    }, indent=2))
    print(f"Saved MIM-Net DELBOT comparison to {args.out}")


if __name__ == "__main__":
    main()
