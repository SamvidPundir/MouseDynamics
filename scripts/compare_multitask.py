"""Paired comparison of multi-task MIM-Net vs multi-task GBM, plus the
robustness verdict.

Pairs per seed (both trainers use identical DELBOT folds for the same seed)
and per cell (holdout, prefix). Timing-stress drops come from the stress runs,
where each model scores the same held-out humans and the same re-timed bots.

Verdict criteria (DELBOT only; not a deployment FPR):
  1. mean held-out-generator AUC >= 0.85 at each of 0.5/1/2 s
  2. no human-source holdout AUC < 0.80 at 0.5/1/2 s
  3. mean timing-stress AUC drop <= 0.05 at 0.5/1/2 s
  4. Phase-1 official test AUC >= 0.99 at every prefix
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CORE_PREFIXES = ("0.5", "1", "2")


def _load(report_dir: Path) -> dict[int, dict]:
    reports = {}
    for path in sorted(report_dir.glob("seed_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        reports[int(report["seed"])] = report
    return reports


def _only_schema(section: dict, preferred: str) -> dict:
    if preferred in section:
        return section[preferred]
    if len(section) == 1:
        return next(iter(section.values()))
    raise KeyError(f"Schema {preferred!r} not found in {sorted(section)}")


def _cells(report: dict, schema: str, key: str = "supervised") -> dict:
    """{(kind, name, prefix): auc}"""
    out = {}
    for kind in ("generator_holdout", "source_holdout"):
        section = report.get(kind) or {}
        if not section:
            continue
        for name, entry in _only_schema(section, schema).items():
            for prefix, metric in entry.get(key, {}).items():
                out[(kind, name, prefix)] = metric
    return out


def _mean(values):
    return float(np.mean(values)) if values else None


def paired_difference(mim: dict, gbm: dict) -> dict:
    seeds = sorted(set(mim) & set(gbm))
    if not seeds:
        raise ValueError("No common seeds between MIM-Net and GBM reports")
    table: dict[tuple, dict] = {}
    for seed in seeds:
        m, g = _cells(mim[seed], "mimnet_task"), _cells(gbm[seed], "v2_task")
        for cell in set(m) & set(g):
            row = table.setdefault(cell, {"mim": [], "gbm": [], "humans": m[cell]["humans"],
                                          "bots": m[cell]["bots"]})
            row["mim"].append(m[cell]["roc_auc"])
            row["gbm"].append(g[cell]["roc_auc"])
    out = {}
    for (kind, name, prefix), row in sorted(table.items()):
        diff = np.array(row["mim"]) - np.array(row["gbm"])
        out.setdefault(kind, {}).setdefault(name, {})[prefix] = {
            "seeds": len(diff),
            "humans": row["humans"],
            "bots": row["bots"],
            "mimnet_auc_mean": float(np.mean(row["mim"])),
            "gbm_auc_mean": float(np.mean(row["gbm"])),
            "diff_mean": float(diff.mean()),
            "diff_sd": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
        }
    return {"seeds": seeds, "cells": out}


def stress_drop(reports: dict, schema: str) -> dict:
    out = {}
    for seed, report in reports.items():
        clean = _cells(report, schema, "supervised")
        stressed = _cells(report, schema, "supervised_timing_stress")
        for cell in set(clean) & set(stressed):
            kind, name, prefix = cell
            row = out.setdefault(name, {}).setdefault(prefix, {"clean": [], "stress": []})
            row["clean"].append(clean[cell]["roc_auc"])
            row["stress"].append(stressed[cell]["roc_auc"])
    return {
        name: {
            prefix: {
                "clean_auc_mean": float(np.mean(v["clean"])),
                "stress_auc_mean": float(np.mean(v["stress"])),
                "drop_mean": float(np.mean(v["clean"]) - np.mean(v["stress"])),
                "seeds": len(v["clean"]),
            }
            for prefix, v in sorted(prefixes.items())
        }
        for name, prefixes in sorted(out.items())
    }


def verdict(reports: dict, schema: str, drops: dict) -> dict:
    gen, src, phase1 = {}, {}, []
    for report in reports.values():
        for (kind, name, prefix), metric in _cells(report, schema).items():
            if prefix not in CORE_PREFIXES:
                continue
            target = gen if kind == "generator_holdout" else src
            target.setdefault(prefix, {}).setdefault(name, []).append(metric["roc_auc"])
        phase1 += [m["roc_auc"] for m in report.get("final_model_phase1_official_test", {}).values()]
    gen_mean = {p: _mean([np.mean(v) for v in names.values()]) for p, names in sorted(gen.items())}
    src_min = {p: min((float(np.mean(v)), n) for n, v in names.items()) for p, names in sorted(src.items())}
    drop_mean = {
        p: _mean([d[p]["drop_mean"] for d in drops.values() if p in d]) for p in CORE_PREFIXES
    } if drops else {}
    checks = {
        "1_generator_auc_ge_0.85": {
            "values": gen_mean,
            "pass": bool(gen_mean) and all(v >= 0.85 for v in gen_mean.values()),
        },
        "2_no_source_below_0.80": {
            "values": {p: {"min_auc": v, "source": n} for p, (v, n) in src_min.items()},
            "pass": bool(src_min) and all(v >= 0.80 for v, _ in src_min.values()),
        },
        "3_timing_stress_drop_le_0.05": {
            "values": drop_mean,
            "pass": (bool(drop_mean) and all(v is not None and v <= 0.05 for v in drop_mean.values()))
            if drops else None,
        },
        "4_phase1_test_auc_ge_0.99": {
            "min_auc": min(phase1) if phase1 else None,
            "pass": bool(phase1) and min(phase1) >= 0.99,
        },
    }
    checks["robust_on_delbot"] = all(c["pass"] is True for c in checks.values() if isinstance(c, dict))
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mimnet_dir", type=Path, default=Path("results/multitask_mimnet"))
    parser.add_argument("--gbm_dir", type=Path, default=Path("results/multitask_gbm"))
    parser.add_argument("--gbm_stress_dir", type=Path, default=Path("results/multitask_gbm_stress"))
    parser.add_argument("--out", type=Path, default=Path("results/multitask_comparison.json"))
    args = parser.parse_args()

    mim, gbm, gbm_stress = _load(args.mimnet_dir), _load(args.gbm_dir), _load(args.gbm_stress_dir)
    # Verdict uses the seeds MIM-Net has, so both models are judged on the same folds.
    seeds = sorted(set(mim) & set(gbm))
    gbm_same = {s: gbm[s] for s in seeds}
    mim_drops = stress_drop(mim, "mimnet_task")
    gbm_drops = stress_drop(gbm_stress, "v2_task")
    result = {
        "note": ("DELBOT is a synthetic circle-drawing task; Phase-1 test has 15 humans. "
                 "None of this is a deployment false-positive rate."),
        "paired_auc_difference_mimnet_minus_gbm": paired_difference(mim, gbm),
        "timing_stress": {"mimnet": mim_drops, "gbm": gbm_drops},
        "verdict": {
            "mimnet": verdict(mim, "mimnet_task", mim_drops),
            "gbm": verdict(gbm_same, "v2_task", gbm_drops),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["verdict"], indent=2))
    print(f"Saved comparison to {args.out}")


if __name__ == "__main__":
    main()
