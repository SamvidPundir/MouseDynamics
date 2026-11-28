"""Summarise the component ablations (MIM-Net: time encoding, absolute x/y,
contrastive loss; MoPE-Net: motor prior).

MIM-Net (results/mimnet_ablation_v3/seed_*/): 15% web data, 3-fold user-grouped
CV, 3 seeds. For each setting we report mean +- sd over seeds of the same-domain
AUC, the timing-stress AUC and the cross-domain DELBOT AUC, plus the paired
difference to the base model of the same seed (same folds, same data).

MoPE-Net (results/multitask_mope/): leave-one-generator-out on DELBOT, seed 0,
5 folds; v2 (seed_0.json) vs no_pretrain vs no_prior.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MIM_DIR = ROOT / "results" / "mimnet_ablation_v3"
MOPE_DIR = ROOT / "results" / "multitask_mope"
METRICS = {"same_domain": "mean_auc", "timing_stress": "stress_mean_auc", "delbot": "delbot_mean_auc"}
SETTINGS = ("base", "t2v_none", "t2v_index", "noxy", "nocon")
PREFIXES = ("0.5", "1", "2")


def mimnet_summary() -> dict:
    out = {}
    seeds = sorted(MIM_DIR.glob("seed_*"))
    for variant in ("gated_cls", "raw_cls"):
        out[variant] = {}
        for setting in SETTINGS:
            values = {m: [] for m in METRICS}
            deltas = {m: [] for m in METRICS}
            for seed_dir in seeds:
                path, base = seed_dir / f"{variant}_{setting}.json", seed_dir / f"{variant}_base.json"
                if not (path.is_file() and base.is_file()):
                    continue
                r, b = json.loads(path.read_text()), json.loads(base.read_text())
                if not all(k in r for k in METRICS.values()) or not all(k in b for k in METRICS.values()):
                    continue
                for name, key in METRICS.items():
                    values[name].append(r[key])
                    deltas[name].append(r[key] - b[key])
            if not values["same_domain"]:
                continue
            out[variant][setting] = {"seeds": len(values["same_domain"])}
            for name in METRICS:
                v, d = np.array(values[name]), np.array(deltas[name])
                out[variant][setting][name] = {
                    "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                    "delta_vs_base_mean": float(d.mean()),
                    "delta_vs_base_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                    "per_seed": [round(float(x), 4) for x in v]}
    return out


def mope_summary() -> dict:
    files = {"v2": MOPE_DIR / "seed_0.json", "no_pretrain": MOPE_DIR / "ablation_no_pretrain.json",
             "no_prior": MOPE_DIR / "ablation_no_prior.json"}
    out = {}
    for name, path in files.items():
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        if len(report.get("folds_run", range(5))) != 5 or "seconds" not in report:  # "seconds" is written only on completion
            continue
        out[name] = {}
        for generator, entry in report["generator_holdout"]["mope_task"].items():
            cells = entry["supervised"]
            out[name][generator] = {p: {"roc_auc": round(cells[p]["roc_auc"], 3),
                                        "tpr": round(cells[p]["tpr_at_5pct_validation_human_threshold"], 3),
                                        "fpr": round(cells[p]["fpr_at_5pct_validation_human_threshold"], 3),
                                        "bots": cells[p]["bots"]}
                                    for p in PREFIXES if p in cells}
    return out


def main() -> None:
    summary = {"note": __doc__.strip(), "mimnet": mimnet_summary(), "mope": mope_summary()}
    MIM_DIR.mkdir(parents=True, exist_ok=True)
    (MIM_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for variant, rows in summary["mimnet"].items():
        print(f"\nMIM-Net {variant}  (mean over seeds; paired delta vs base in brackets)")
        for setting, row in rows.items():
            cells = [f"{name} {row[name]['mean']:.3f}±{row[name]['sd']:.3f} ({row[name]['delta_vs_base_mean']:+.3f})"
                     for name in METRICS]
            print(f"  {setting:10s} n={row['seeds']}  " + "  ".join(cells))
    for name, gens in summary["mope"].items():
        print(f"\nMoPE {name}: " + "  ".join(f"{g} " + "/".join(str(c['roc_auc']) for c in cells.values())
                                            for g, cells in gens.items()))
    print(f"\nsaved {MIM_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
