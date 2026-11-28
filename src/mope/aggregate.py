from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mope.calibration import binary_metrics


_METRICS = (
    "roc_auc",
    "pr_auc",
    "expected_calibration_error_10_bins",
    "balanced_accuracy_at_0_5",
)
_OPERATING_METRICS = (
    "bot_tpr_at_tau_bot",
    "human_fpr_at_tau_bot",
    "human_tnr_at_tau_human",
    "bot_fnr_at_tau_human",
)


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _standard_deviation(values: list[float]) -> float | None:
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def _aggregate_family(
    reports: list[dict],
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> dict:
    reports = sorted(reports, key=lambda report: report["seed"])
    seeds = [int(report["seed"]) for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seed reports found: {seeds}")

    rows_by_seed = {
        int(report["seed"]): {}
        for report in reports
    }
    for report in reports:
        seed = int(report["seed"])
        for row in report["predictions"]:
            key = (float(row["prefix_seconds"]), row["session_id"])
            if key in rows_by_seed[seed]:
                raise ValueError(f"Duplicate session-prefix in seed {seed}: {key}")
            rows_by_seed[seed][key] = row
    keys_by_seed = [set(rows) for rows in rows_by_seed.values()]
    if any(keys != keys_by_seed[0] for keys in keys_by_seed[1:]):
        raise ValueError("Seed reports do not contain the same sessions and prefixes")
    for key in keys_by_seed[0]:
        labels = {rows[key]["label"] for rows in rows_by_seed.values()}
        if len(labels) != 1:
            raise ValueError(f"Conflicting labels across seed reports for {key}")

    prefix_results = {}
    prefixes = sorted({key[0] for key in keys_by_seed[0]})
    for prefix in prefixes:
        session_ids = sorted(
            session_id
            for row_prefix, session_id in keys_by_seed[0]
            if row_prefix == prefix
        )
        if not session_ids:
            continue
        labels = np.asarray(
            [rows_by_seed[seeds[0]][(prefix, session_id)]["label"] for session_id in session_ids],
            dtype=np.int64,
        )
        probabilities = {
            seed: np.asarray(
                [
                    rows_by_seed[seed][(prefix, session_id)]["p_bot"]
                    for session_id in session_ids
                ],
                dtype=np.float64,
            )
            for seed in seeds
        }
        metrics_by_seed = {
            str(seed): binary_metrics(labels, probabilities[seed])
            for seed in seeds
        }
        bootstrap_values: dict[str, list[float]] = {
            name: [] for name in _METRICS
        }
        for _ in range(bootstrap_samples):
            indices = rng.integers(0, len(labels), size=len(labels))
            replicate_metrics = [
                binary_metrics(labels[indices], probabilities[seed][indices])
                for seed in seeds
            ]
            for name in _METRICS:
                available = [
                    result[name]
                    for result in replicate_metrics
                    if result[name] is not None
                ]
                if available:
                    bootstrap_values[name].append(float(np.mean(available)))

        mean_metrics = {}
        standard_deviations = {}
        confidence_intervals = {}
        for name in _METRICS:
            values = [
                float(result[name])
                for result in metrics_by_seed.values()
                if result[name] is not None
            ]
            mean_metrics[name] = _mean(values)
            standard_deviations[name] = _standard_deviation(values)
            replicates = bootstrap_values[name]
            confidence_intervals[name] = (
                None
                if not replicates
                else [
                    float(np.quantile(replicates, 0.025)),
                    float(np.quantile(replicates, 0.975)),
                ]
            )
        operating_by_seed = {}
        operating_means = {}
        operating_standard_deviations = {}
        for name in _OPERATING_METRICS:
            values = {
                str(report["seed"]): report.get(
                    "operating_point_metrics", {}
                ).get(str(prefix), {}).get(name)
                for report in reports
            }
            available = [
                float(value) for value in values.values() if value is not None
            ]
            operating_by_seed[name] = values
            operating_means[name] = _mean(available)
            operating_standard_deviations[name] = _standard_deviation(available)
        prefix_results[str(prefix)] = {
            "sessions": len(session_ids),
            "humans": int(np.sum(labels == 0)),
            "bots": int(np.sum(labels == 1)),
            "per_seed": metrics_by_seed,
            "mean_across_seeds": mean_metrics,
            "seed_standard_deviation": standard_deviations,
            "session_bootstrap_95_percentile_ci_for_seed_mean": confidence_intervals,
            "operating_point_per_seed": operating_by_seed,
            "operating_point_mean_across_seeds": operating_means,
            "operating_point_seed_standard_deviation": operating_standard_deviations,
        }

    decision_metrics = {}
    for name in (
        "decision_coverage",
        "median_time_to_decision_seconds",
        "p90_time_to_decision_seconds",
    ):
        values = [
            report["time_to_decision"][name]
            for report in reports
            if report.get("time_to_decision", {}).get(name) is not None
        ]
        decision_metrics[name] = {
            "mean_across_seeds": _mean(values),
            "seed_standard_deviation": _standard_deviation(values),
        }
    return {
        "seeds": seeds,
        "prefix_metrics": prefix_results,
        "subgroup_metrics": _aggregate_subgroups(reports),
        "time_to_decision": decision_metrics,
    }


def _aggregate_subgroups(reports: list[dict]) -> dict:
    result = {}
    for category in ("source_metrics", "family_metrics"):
        grouped: dict[str, dict[str, list[tuple[int, dict]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for report in reports:
            seed = int(report["seed"])
            for group, prefix_metrics in report.get(category, {}).items():
                for prefix, metrics in prefix_metrics.items():
                    grouped[group][prefix].append((seed, metrics))
        category_result = {}
        for group, prefixes in grouped.items():
            category_result[group] = {}
            for prefix, seed_metrics in prefixes.items():
                seed_metrics.sort(key=lambda item: item[0])
                metric_summary = {}
                for metric in _METRICS:
                    values = [
                        float(metrics[metric])
                        for _, metrics in seed_metrics
                        if metrics.get(metric) is not None
                    ]
                    metric_summary[metric] = {
                        "mean_across_seeds": _mean(values),
                        "seed_standard_deviation": _standard_deviation(values),
                    }
                category_result[group][prefix] = {
                    "sessions": seed_metrics[0][1]["sessions"],
                    "per_seed": {
                        str(seed): metrics for seed, metrics in seed_metrics
                    },
                    "summary": metric_summary,
                }
        result[category] = category_result
    return result


def aggregate_reports(
    reports: list[dict],
    bootstrap_samples: int = 1000,
    seed: int = 0,
    expected_seed_count: int | None = None,
) -> dict:
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if expected_seed_count is not None and expected_seed_count < 1:
        raise ValueError("expected_seed_count must be positive")
    if not reports:
        raise ValueError("No evaluation reports were provided")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for report in reports:
        groups = report.get("annotation_groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError("Each report must identify its annotation_groups")
        family_key = "+".join(sorted(str(group) for group in groups))
        grouped[family_key].append(report)
    if expected_seed_count is not None:
        for family, family_reports in grouped.items():
            if len(family_reports) != expected_seed_count:
                raise ValueError(
                    f"{family}: expected {expected_seed_count} seed reports, "
                    f"found {len(family_reports)}"
                )

    rng = np.random.default_rng(seed)
    return {
        "model": "MoPE-Net (Branch A + C)",
        "aggregation": (
            "Mean metrics over training seeds; percentile confidence intervals "
            "bootstrap official test sessions and average the per-seed metric."
        ),
        "bootstrap_samples": bootstrap_samples,
        "families": {
            family: _aggregate_family(items, bootstrap_samples, rng)
            for family, items in sorted(grouped.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate multi-seed MoPE official-test reports"
    )
    parser.add_argument("--report_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--expected_seeds", type=int, default=5)
    args = parser.parse_args()

    report_paths = sorted(args.report_dir.rglob("*_test.json"))
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in report_paths
    ]
    result = aggregate_reports(
        reports,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        expected_seed_count=args.expected_seeds,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved aggregate report to {args.out}")


if __name__ == "__main__":
    main()
