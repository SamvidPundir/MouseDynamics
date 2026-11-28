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


def _mean(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None]
    return statistics.fmean(finite) if finite else None


def _metric_comparison(
    reports: list[dict],
    section: str,
    family: str | None = None,
) -> dict:
    if section == "bot_family_vs_heldout_humans" and family is None:
        families = sorted(set.intersection(*[
            set(report["original_normalization"][section])
            & set(report["delbot_human_reference_normalization"][section])
            for report in reports
        ]))
        return {
            bot_family: _metric_comparison(reports, section, bot_family)
            for bot_family in families
        }

    def metric_blocks(report: dict, condition: str) -> dict:
        blocks = report[condition][section]
        return blocks[family] if family is not None else blocks

    prefixes = sorted(set.intersection(*[
        set(metric_blocks(report, "original_normalization"))
        & set(metric_blocks(report, "delbot_human_reference_normalization"))
        for report in reports
    ]), key=float)
    result = {}
    for prefix in prefixes:
        original_blocks = [
            metric_blocks(report, "original_normalization")[prefix]
            for report in reports
        ]
        adapted_blocks = [
            metric_blocks(report, "delbot_human_reference_normalization")[prefix]
            for report in reports
        ]
        result[prefix] = {
            "counts": {
                key: original_blocks[0][key]
                for key in ("sessions", "humans", "bots")
            },
            "original_mean_across_seeds": {
                metric: _mean([block.get(metric) for block in original_blocks])
                for metric in METRIC_KEYS
            },
            "delbot_reference_mean_across_seeds": {
                metric: _mean([block.get(metric) for block in adapted_blocks])
                for metric in METRIC_KEYS
            },
            "adapted_minus_original": {
                metric: _mean([
                    (
                        None
                        if original.get(metric) is None or adapted.get(metric) is None
                        else float(adapted[metric]) - float(original[metric])
                    )
                    for original, adapted in zip(original_blocks, adapted_blocks)
                ])
                for metric in METRIC_KEYS
            },
            "per_seed": {
                str(report["seed"]): {
                    "original": {
                        metric: original.get(metric)
                        for metric in METRIC_KEYS
                    },
                    "delbot_human_reference": {
                        metric: adapted.get(metric)
                        for metric in METRIC_KEYS
                    },
                }
                for report, original, adapted in zip(
                    reports, original_blocks, adapted_blocks
                )
            },
        }
    return result


def _operating_comparison(reports: list[dict]) -> dict:
    prefixes = sorted(set.intersection(*[
        set(report["original_normalization"]["transferred_web_thresholds"])
        & set(report["delbot_human_reference_normalization"]["transferred_web_thresholds"])
        for report in reports
    ]), key=float)
    result = {}
    for prefix in prefixes:
        original_blocks = [
            report["original_normalization"]["transferred_web_thresholds"][prefix]
            for report in reports
        ]
        adapted_blocks = [
            report["delbot_human_reference_normalization"]["transferred_web_thresholds"][prefix]
            for report in reports
        ]
        result[prefix] = {
            "human_sessions": original_blocks[0]["human_sessions"],
            "bot_sessions": original_blocks[0]["bot_sessions"],
            "original_mean_across_seeds": {
                rate: _mean([block.get(rate) for block in original_blocks])
                for rate in OPERATING_RATE_KEYS
            },
            "delbot_reference_mean_across_seeds": {
                rate: _mean([block.get(rate) for block in adapted_blocks])
                for rate in OPERATING_RATE_KEYS
            },
            "per_seed": {
                str(report["seed"]): {
                    "original": {
                        rate: original.get(rate)
                        for rate in OPERATING_RATE_KEYS
                    },
                    "delbot_human_reference": {
                        rate: adapted.get(rate)
                        for rate in OPERATING_RATE_KEYS
                    },
                }
                for report, original, adapted in zip(
                    reports, original_blocks, adapted_blocks
                )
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
        for field in ("split", "evaluation_sessions"):
            if report[field] != reference[field]:
                raise ValueError(
                    f"Adaptation reports do not use identical {field}; "
                    "rerun with a common --split_seed"
                )
        for condition in (
            "original_normalization",
            "delbot_human_reference_normalization",
        ):
            for prefix, block in reference[condition]["prefix_counts"].items():
                if report[condition]["prefix_counts"].get(prefix) != block:
                    raise ValueError(
                        f"Adaptation reports disagree on {condition} denominators"
                    )

    return {
        "evaluation": (
            "Mean across seeds on the identical session-disjoint DELBOT cohort; "
            "seed means are not confidence intervals"
        ),
        "seeds": actual_seeds,
        "split": reference["split"],
        "evaluation_sessions": reference["evaluation_sessions"],
        "typicality_statistics_by_seed": {
            str(report["seed"]): report["typicality_statistics"]
            for report in reports
        },
        "prefix_counts": {
            "original_normalization": reference[
                "original_normalization"
            ]["prefix_counts"],
            "delbot_human_reference_normalization": reference[
                "delbot_human_reference_normalization"
            ]["prefix_counts"],
        },
        "overall_prefix_metrics": _metric_comparison(reports, "prefix_metrics"),
        "bot_family_vs_heldout_humans": _metric_comparison(
            reports, "bot_family_vs_heldout_humans"
        ),
        "transferred_web_thresholds": _operating_comparison(reports),
        "interpretation_note": (
            "DELBOT human statistics define an unlabeled target-domain adaptation "
            "reference set. Reference sessions are excluded from evaluation, but "
            "participant overlap is unknown. Thresholds and temperatures remain "
            "from web-domain calibration. These diagnostic results are not "
            "deployment-population performance estimates."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate DELBOT normalization comparisons across checkpoints"
    )
    parser.add_argument("--report_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected_seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()

    reports = []
    for seed in args.expected_seeds:
        path = args.report_dir / f"adaptation_seed_{seed}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing DELBOT adaptation report: {path}")
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    result = aggregate_reports(reports, args.expected_seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved DELBOT normalization aggregate to {args.out}")


if __name__ == "__main__":
    main()
