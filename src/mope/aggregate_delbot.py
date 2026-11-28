from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


METRIC_KEYS = (
    "roc_auc",
    "pr_auc",
    "expected_calibration_error_10_bins",
    "accuracy_at_0_5",
    "balanced_accuracy_at_0_5",
    "tpr_at_0_5",
    "fpr_at_0_5",
)
OPERATING_RATE_KEYS = (
    "bot_tpr_at_tau_bot",
    "human_fpr_at_tau_bot",
    "human_tnr_at_tau_human",
    "bot_fnr_at_tau_human",
)


def _mean_metric_block(blocks: list[dict]) -> dict:
    result = {}
    for key in METRIC_KEYS:
        values = [
            float(block[key])
            for block in blocks
            if block.get(key) is not None
        ]
        result[key] = statistics.fmean(values) if values else None
    return result


def _aggregate_group_metrics(reports: list[dict], key: str) -> dict:
    group_names = sorted(set.intersection(*[
        set(report[key]) for report in reports
    ]))
    result = {}
    for group in group_names:
        prefixes = sorted(set.intersection(*[
            set(report[key][group]) for report in reports
        ]), key=float)
        result[group] = {}
        for prefix in prefixes:
            blocks = [report[key][group][prefix] for report in reports]
            result[group][prefix] = {
                "sessions": blocks[0]["sessions"],
                "humans": blocks[0]["humans"],
                "bots": blocks[0]["bots"],
                "mean_across_seeds": _mean_metric_block(blocks),
                "per_seed": {
                    str(report["seed"]): {
                        metric: block.get(metric)
                        for metric in METRIC_KEYS
                    }
                    for report, block in zip(reports, blocks)
                },
            }
    return result


def _aggregate_prefix_metrics(reports: list[dict]) -> dict:
    prefixes = sorted(set.intersection(*[
        set(report["prefix_metrics"]) for report in reports
    ]), key=float)
    result = {}
    for prefix in prefixes:
        blocks = [report["prefix_metrics"][prefix] for report in reports]
        result[prefix] = {
            "sessions": blocks[0]["sessions"],
            "humans": blocks[0]["humans"],
            "bots": blocks[0]["bots"],
            "mean_across_seeds": _mean_metric_block(blocks),
            "per_seed": {
                str(report["seed"]): {
                    metric: block.get(metric)
                    for metric in METRIC_KEYS
                }
                for report, block in zip(reports, blocks)
            },
        }
    return result


def _aggregate_detection_rates(reports: list[dict], key: str) -> dict:
    group_names = sorted(set.intersection(*[
        set(report[key]) for report in reports
    ]))
    rate_keys = (
        "bot_tpr_at_0_5",
        "human_fpr_at_0_5",
        "bot_tpr_at_transferred_web_tau_bot",
        "human_fpr_at_transferred_web_tau_bot",
    )
    result = {}
    for group in group_names:
        prefixes = sorted(set.intersection(*[
            set(report[key][group]) for report in reports
        ]), key=float)
        result[group] = {}
        for prefix in prefixes:
            blocks = [report[key][group][prefix] for report in reports]
            result[group][prefix] = {
                "sessions": blocks[0]["sessions"],
                "humans": blocks[0]["humans"],
                "bots": blocks[0]["bots"],
                "mean_detection_rates_across_seeds": {
                    rate: (
                        statistics.fmean(
                            float(block[rate])
                            for block in blocks
                            if block.get(rate) is not None
                        )
                        if any(block.get(rate) is not None for block in blocks)
                        else None
                    )
                    for rate in rate_keys
                },
                "transferred_web_tau_bot_by_seed": {
                    str(report["seed"]): block["transferred_web_tau_bot"]
                    for report, block in zip(reports, blocks)
                },
            }
    return result


def _aggregate_operating_points(reports: list[dict]) -> dict:
    prefixes = sorted(set.intersection(*[
        set(report["transferred_web_calibration_operating_points"])
        for report in reports
    ]), key=float)
    result = {}
    for prefix in prefixes:
        blocks = [
            report["transferred_web_calibration_operating_points"][prefix]
            for report in reports
        ]
        for count in ("human_sessions", "bot_sessions"):
            if any(block[count] != blocks[0][count] for block in blocks[1:]):
                raise ValueError("DELBOT operating-point denominators differ by seed")
        result[prefix] = {
            "human_sessions": blocks[0]["human_sessions"],
            "bot_sessions": blocks[0]["bot_sessions"],
            "mean_across_seeds": {
                rate: (
                    statistics.fmean(
                        float(block[rate])
                        for block in blocks
                        if block.get(rate) is not None
                    )
                    if any(block.get(rate) is not None for block in blocks)
                    else None
                )
                for rate in OPERATING_RATE_KEYS
            },
            "per_seed": {
                str(report["seed"]): {
                    "tau_bot_calibrated_logit": block[
                        "tau_bot_calibrated_logit"
                    ],
                    "tau_human_calibrated_logit": block[
                        "tau_human_calibrated_logit"
                    ],
                    **{rate: block.get(rate) for rate in OPERATING_RATE_KEYS},
                }
                for report, block in zip(reports, blocks)
            },
        }
    return result


def aggregate_reports(reports: list[dict], expected_seeds: list[int]) -> dict:
    reports = sorted(reports, key=lambda report: int(report["seed"]))
    actual_seeds = [int(report["seed"]) for report in reports]
    if actual_seeds != sorted(expected_seeds) or len(set(actual_seeds)) != len(actual_seeds):
        raise ValueError(
            f"Expected reports for seeds {sorted(expected_seeds)}, found {actual_seeds}"
        )
    reference = reports[0]
    for report in reports[1:]:
        for field in ("sessions", "human_sessions", "synthetic_bot_sessions", "prefix_coverage"):
            if report[field] != reference[field]:
                raise ValueError(f"DELBOT reports disagree on {field}")
        if set(report["prefix_metrics"]) != set(reference["prefix_metrics"]):
            raise ValueError("DELBOT reports disagree on prefix_metrics prefixes")
        for prefix, reference_block in reference["prefix_metrics"].items():
            for count in ("sessions", "humans", "bots"):
                if report["prefix_metrics"][prefix][count] != reference_block[count]:
                    raise ValueError("DELBOT reports disagree on prefix metric denominators")
        for field in (
            "source_metrics",
            "family_metrics",
            "source_detection_rates",
            "family_detection_rates",
        ):
            if set(report[field]) != set(reference[field]):
                raise ValueError(f"DELBOT reports disagree on {field} groups")
            for group in reference[field]:
                if set(report[field][group]) != set(reference[field][group]):
                    raise ValueError(
                        f"DELBOT reports disagree on {field} prefixes for {group}"
                    )
                for prefix in reference[field][group]:
                    for count in ("sessions", "humans", "bots"):
                        if report[field][group][prefix][count] != (
                            reference[field][group][prefix][count]
                        ):
                            raise ValueError(
                                f"DELBOT reports disagree on {field} denominators"
                            )

    return {
        "evaluation": "Descriptive mean of seed metrics on the same DELBOT sessions",
        "seed_count": len(reports),
        "seeds": actual_seeds,
        "sessions": reference["sessions"],
        "human_sessions": reference["human_sessions"],
        "synthetic_bot_sessions": reference["synthetic_bot_sessions"],
        "minimum_sample_requirement_per_class": reference[
            "minimum_sample_requirement_per_class"
        ],
        "prefix_coverage": reference["prefix_coverage"],
        "prefix_metrics": _aggregate_prefix_metrics(reports),
        "source_metrics": _aggregate_group_metrics(reports, "source_metrics"),
        "family_metrics": _aggregate_group_metrics(reports, "family_metrics"),
        "transferred_web_calibration_operating_points": (
            _aggregate_operating_points(reports)
        ),
        "source_detection_rates": _aggregate_detection_rates(
            reports, "source_detection_rates"
        ),
        "family_detection_rates": _aggregate_detection_rates(
            reports, "family_detection_rates"
        ),
        "interpretation_note": (
            "Seed averages are not confidence intervals and do not increase the "
            "number of independent sessions. DELBOT is a synthetic circle-task "
            "domain; human FPR is not a deployment-population estimate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate DELBOT evaluation reports across model seeds"
    )
    parser.add_argument("--report_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected_seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()

    reports = []
    for seed in args.expected_seeds:
        path = args.report_dir / f"seed_{seed}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing DELBOT seed report: {path}")
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    result = aggregate_reports(reports, args.expected_seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved DELBOT aggregate to {args.out}")


if __name__ == "__main__":
    main()
