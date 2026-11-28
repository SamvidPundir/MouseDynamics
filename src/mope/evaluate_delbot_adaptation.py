from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mope.calibration import binary_metrics
from mope.data import (
    PrefixDataset,
    TrajectoryRecord,
    collate_prefix_batch,
    load_delbot_records,
)
from mope.evaluate import _operating_point_metrics, _score_records
from mope.train import PREFIXES, _forward


METRIC_PREFIXES = (0.5, 1.0, 2.0, 5.0, 10.0)
MINIMUM_CLASS_SESSIONS = 50


def split_human_reference(
    human_records: list[TrajectoryRecord],
    reference_fraction: float = 0.5,
    seed: int = 1701,
) -> tuple[list[TrajectoryRecord], list[TrajectoryRecord]]:
    if not 0.0 < reference_fraction < 1.0:
        raise ValueError("reference_fraction must be between zero and one")
    if not human_records or any(record.label != 0 for record in human_records):
        raise ValueError("Typicality reference splitting accepts human records only")

    by_source: dict[str, list[TrajectoryRecord]] = {}
    for record in human_records:
        by_source.setdefault(record.source, []).append(record)
    if any(len(records) < 2 for records in by_source.values()):
        raise ValueError("Each human source needs at least two sessions for a disjoint split")

    rng = np.random.default_rng(seed)
    reference = []
    evaluation = []
    for source in sorted(by_source):
        source_records = sorted(by_source[source], key=lambda record: record.session_id)
        order = rng.permutation(len(source_records))
        reference_count = int(round(len(source_records) * reference_fraction))
        reference_count = min(max(reference_count, 1), len(source_records) - 1)
        reference.extend(source_records[index] for index in order[:reference_count])
        evaluation.extend(source_records[index] for index in order[reference_count:])

    reference_ids = {record.session_id for record in reference}
    evaluation_ids = {record.session_id for record in evaluation}
    if reference_ids & evaluation_ids:
        raise RuntimeError("Human reference and evaluation sessions overlap")
    if reference_ids | evaluation_ids != {
        record.session_id for record in human_records
    }:
        raise RuntimeError("Human split did not preserve all sessions")
    return (
        sorted(reference, key=lambda record: record.session_id),
        sorted(evaluation, key=lambda record: record.session_id),
    )


@torch.no_grad()
def estimate_human_typicality_statistics(
    model: torch.nn.Module,
    human_records: list[TrajectoryRecord],
    device: torch.device,
    batch_size: int,
) -> tuple[float, float, int]:
    if not human_records or any(record.label != 0 for record in human_records):
        raise ValueError("Typicality statistics must use human records only")
    model.eval()
    loader = DataLoader(
        PrefixDataset(human_records, (10.0,)),
        batch_size=batch_size,
        collate_fn=collate_prefix_batch,
    )
    residuals = []
    for batch in loader:
        outputs = _forward(model, batch, device)
        mask = batch["target_mask"] & ~batch["padding_mask"]
        residuals.append(outputs["raw_typicality"][mask.to(device)].float().cpu())
    values = torch.cat(residuals)
    values = values[torch.isfinite(values)]
    if values.numel() < 2:
        raise ValueError("At least two finite human residuals are required")
    model.set_typicality_calibration(values)
    return (
        float(model.typicality_mean.detach().cpu()),
        float(model.typicality_std.detach().cpu()),
        int(values.numel()),
    )


def _session_fingerprint(records: list[TrajectoryRecord]) -> str:
    digest = hashlib.sha256()
    for session_id in sorted(record.session_id for record in records):
        digest.update(session_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _score_condition(
    model: torch.nn.Module,
    records: list[TrajectoryRecord],
    device: torch.device,
    batch_size: int,
    temperatures: dict[str, float],
) -> list[dict]:
    durations = {
        record.session_id: float(record.trajectory.elapsed_seconds[-1])
        for record in records
    }
    rows = []
    for row in _score_records(model, records, device, batch_size):
        duration = durations[row["session_id"]]
        if duration < row["prefix_seconds"]:
            continue
        prefix_key = str(row["prefix_seconds"])
        calibrated_logit = row["logit"] / float(temperatures.get(prefix_key, 1.0))
        rows.append(
            {
                **row,
                "calibrated_logit": float(calibrated_logit),
                "p_bot": float(torch.sigmoid(torch.tensor(calibrated_logit))),
                "observed_duration_seconds": duration,
            }
        )
    return rows


def _paired_family_metrics(rows: list[dict]) -> dict[str, dict]:
    results = {}
    bot_families = sorted({
        row["family"] for row in rows if row["label"] == 1
    })
    for family in bot_families:
        results[family] = {}
        for prefix in METRIC_PREFIXES:
            samples = [
                row for row in rows
                if row["prefix_seconds"] == prefix
                and (row["label"] == 0 or row["family"] == family)
            ]
            labels = np.asarray([row["label"] for row in samples])
            if len(np.unique(labels)) < 2:
                continue
            results[family][str(prefix)] = binary_metrics(
                labels,
                np.asarray([row["p_bot"] for row in samples]),
            )
    return results


def _condition_metrics(
    rows: list[dict],
    thresholds: dict[str, dict],
) -> dict:
    prefix_metrics = {}
    prefix_counts = {}
    for prefix in METRIC_PREFIXES:
        samples = [row for row in rows if row["prefix_seconds"] == prefix]
        counts = Counter(row["label"] for row in samples)
        prefix_counts[str(prefix)] = {
            "heldout_human_sessions": counts[0],
            "synthetic_bot_sessions": counts[1],
            "minimum_50_per_class_met": (
                counts[0] >= MINIMUM_CLASS_SESSIONS
                and counts[1] >= MINIMUM_CLASS_SESSIONS
            ),
        }
        if samples and len(counts) == 2:
            prefix_metrics[str(prefix)] = binary_metrics(
                np.asarray([row["label"] for row in samples]),
                np.asarray([row["p_bot"] for row in samples]),
            )
    return {
        "prefix_counts": prefix_counts,
        "prefix_metrics": prefix_metrics,
        "bot_family_vs_heldout_humans": _paired_family_metrics(rows),
        "transferred_web_thresholds": _operating_point_metrics(
            rows, thresholds
        ),
    }


def _source_counts(records: list[TrajectoryRecord]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {}
    for record in records:
        counts.setdefault(record.source, Counter())[record.label] += 1
    return {
        source: {
            "humans": int(source_counts[0]),
            "bots": int(source_counts[1]),
        }
        for source, source_counts in sorted(counts.items())
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    archive_path: Path,
    output_path: Path,
    split_seed: int = 1701,
    reference_fraction: float = 0.5,
    batch_size: int = 32,
    threads: int = 4,
) -> dict:
    if batch_size < 1 or threads < 1:
        raise ValueError("batch_size and threads must be positive")
    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    from mope.model import MoPENet

    model = MoPENet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    records = load_delbot_records(
        archive_path,
        coordinate_scale_px=checkpoint["model_config"]["coordinate_scale_px"],
    )
    humans = [record for record in records if record.label == 0]
    bots = [record for record in records if record.label == 1]
    reference_humans, heldout_humans = split_human_reference(
        humans,
        reference_fraction=reference_fraction,
        seed=split_seed,
    )
    evaluation_records = [*heldout_humans, *bots]
    evaluation_ids = {record.session_id for record in evaluation_records}
    if evaluation_ids & {
        record.session_id for record in reference_humans
    }:
        raise RuntimeError("Reference humans leaked into the evaluation cohort")

    calibration = checkpoint.get("calibration", {})
    temperatures = calibration.get("temperatures", {})
    thresholds = calibration.get("two_thresholds", {})
    original_mean = float(model.typicality_mean.detach().cpu())
    original_std = float(model.typicality_std.detach().cpu())
    original_rows = _score_condition(
        model, evaluation_records, device, batch_size, temperatures
    )

    adapted_mean, adapted_std, residual_count = estimate_human_typicality_statistics(
        model, reference_humans, device, batch_size
    )
    adapted_rows = _score_condition(
        model, evaluation_records, device, batch_size, temperatures
    )
    if [
        (row["session_id"], row["prefix_seconds"], row["label"])
        for row in original_rows
    ] != [
        (row["session_id"], row["prefix_seconds"], row["label"])
        for row in adapted_rows
    ]:
        raise RuntimeError("Original and adapted scores use different evaluation samples")

    reference_ids = {record.session_id for record in reference_humans}
    heldout_ids = {record.session_id for record in heldout_humans}
    reference_source_counts = _source_counts(reference_humans)
    heldout_source_counts = _source_counts(heldout_humans)
    bot_source_counts = _source_counts(bots)
    reference_prefix_counts = {}
    for prefix in METRIC_PREFIXES:
        reference_prefix_counts[str(prefix)] = int(sum(
            record.trajectory.elapsed_seconds[-1] >= prefix
            for record in reference_humans
        ))

    report = {
        "model": "MoPE-Net (Branch A + C)",
        "checkpoint": str(checkpoint_path),
        "seed": int(checkpoint.get("args", {}).get("seed", 0)),
        "evaluation": (
            "DELBOT transductive unsupervised human-typicality normalization "
            "diagnostic; no weight updates or DELBOT threshold fitting"
        ),
        "dataset_note": (
            "Human reference and human evaluation sessions are session-disjoint "
            "and source-stratified; participant identifiers are unavailable, so "
            "participant overlap cannot be ruled out. Bots are synthetic."
        ),
        "split": {
            "reference_fraction_per_human_source": reference_fraction,
            "seed": split_seed,
            "reference_humans": len(reference_humans),
            "heldout_humans": len(heldout_humans),
            "synthetic_bots": len(bots),
            "reference_human_source_counts": reference_source_counts,
            "heldout_human_source_counts": heldout_source_counts,
            "synthetic_bot_source_counts": bot_source_counts,
            "reference_human_session_id_sha256": _session_fingerprint(
                reference_humans
            ),
            "heldout_human_session_id_sha256": _session_fingerprint(
                heldout_humans
            ),
            "reference_and_evaluation_session_overlap": len(
                reference_ids & heldout_ids
            ),
            "reference_humans_at_prefix": reference_prefix_counts,
        },
        "typicality_statistics": {
            "original_checkpoint": {
                "mean": original_mean,
                "std": original_std,
            },
            "delbot_human_reference": {
                "mean": adapted_mean,
                "std": adapted_std,
                "finite_raw_residual_count": residual_count,
                "estimation_scope": (
                    "raw NLL-minus-predictive-entropy residuals on the human "
                    "reference sessions, up to 10 seconds per session"
                ),
            },
        },
        "fixed_web_calibration": {
            "temperatures": temperatures,
            "two_thresholds": thresholds,
            "note": "The original web calibration is held fixed in both conditions.",
        },
        "minimum_sample_requirement_per_class": MINIMUM_CLASS_SESSIONS,
        "evaluation_sessions": {
            "heldout_humans": len(heldout_humans),
            "synthetic_bots": len(bots),
            "sources": _source_counts(evaluation_records),
        },
        "original_normalization": _condition_metrics(original_rows, thresholds),
        "delbot_human_reference_normalization": _condition_metrics(
            adapted_rows, thresholds
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare original and DELBOT-human-reference typicality normalization "
            "without retraining MoPE-Net"
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split_seed", type=int, default=1701)
    parser.add_argument("--reference_fraction", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        archive_path=args.archive,
        output_path=args.out,
        split_seed=args.split_seed,
        reference_fraction=args.reference_fraction,
        batch_size=args.batch_size,
        threads=args.threads,
    )
    print(json.dumps(report, indent=2))
    print(f"Saved DELBOT normalization comparison to {args.out}")


if __name__ == "__main__":
    main()
