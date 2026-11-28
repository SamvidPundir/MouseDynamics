"""Figures for the B.Tech report (results/figures).

Uses the report's model names (MVT = MIM-Net, MoPE-Net, GBM) and the shared
plotting helpers of make_report_figures.py. All values are read from results/.
Run:  python scripts/make_btp_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_report_figures as mrf  # noqa: E402
from make_report_figures import (  # noqa: E402
    C1, C2, C3, GENERATORS, GEN_LABEL, DEVICES, plt, load, grouped_bars, chance, bottom_legend,
)

OUT = mrf.ROOT / "results" / "figures"
PREFIXES = ["0.5", "1", "2"]


def _cell(section, key, p, metric, mean_suffix=False):
    block = section.get(key, {}).get("supervised", {}).get(p)
    if not block:
        return np.nan
    return block.get(metric + ("_mean" if mean_suffix else ""), np.nan)


def fig_generator_holdout_three():
    gbm = load("results/multitask_gbm/summary.json")["generator_holdout"]["v2_task"]
    mvt = load("results/multitask_mimnet/seed_0.json")["generator_holdout"]["mimnet_task"]
    mope = load("results/multitask_mope/seed_0.json")["generator_holdout"]["mope_task"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, p in zip(axes, PREFIXES):
        keys = [g for g in GENERATORS if p == "0.5" or g != "gan"]
        vals = [
            [_cell(mvt, g, p, "roc_auc") for g in keys],
            [_cell(mope, g, p, "roc_auc") for g in keys],
            [_cell(gbm, g, p, "roc_auc", True) for g in keys],
        ]
        grouped_bars(ax, [GEN_LABEL[g] for g in keys], ["MVT", "MoPE-Net", "GBM"], vals,
                     colors=[C2, C3, C1])
        ax.set_title(f"{p} s")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=8)
        chance(ax)
    axes[0].set_ylabel("ROC AUC")
    fig.suptitle("Held-out bot generator: all three models (multi-task)")
    bottom_legend(fig, axes[0], ncol=3)
    return fig


def fig_device_holdout():
    gbm = load("results/multitask_gbm/summary.json")["source_holdout"]["v2_task"]
    mvt = load("results/multitask_mimnet/seed_0.json")["source_holdout"]["mimnet_task"]
    keys = [f"delbot:circles_human_{d}" for d in DEVICES]
    p = "0.5"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, ylabel, ref, ref_label in (
        (axes[0], "roc_auc", "ROC AUC", 0.5, "chance"),
        (axes[1], "fpr_at_5pct_validation_human_threshold", "Human FPR", 0.05, "target 5%"),
    ):
        vals = [[_cell(mvt, k, p, metric) for k in keys], [_cell(gbm, k, p, metric, True) for k in keys]]
        grouped_bars(ax, DEVICES, ["MVT", "GBM"], vals, colors=[C2, C1], width=0.6)
        ax.set_ylim(0, 1)
        ax.set_ylabel(ylabel)
        chance(ax, ref, ref_label)
    axes[0].set_title("Ranking (AUC)")
    axes[1].set_title("False-positive rate at the transferred threshold")
    fig.suptitle("Held-out human device, 0.5 s prefix")
    bottom_legend(fig, axes[0], ncol=2)
    return fig


def fig_timing_stress():
    v1 = load("results/multitask_mimnet/seed_0.json")["generator_holdout"]["mimnet_task"]
    v2 = load("results/multitask_mimnet_v2/seed_0.json")["generator_holdout"]["mimnet_task"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, p in zip(axes, PREFIXES):
        keys = [g for g in GENERATORS if g in v1 and p in v1[g]["supervised"]]
        series = []
        for model in (v1, v2):
            for kind in ("supervised", "supervised_timing_stress"):
                series.append([model[g].get(kind, {}).get(p, {}).get("roc_auc", np.nan) for g in keys])
        grouped_bars(ax, [GEN_LABEL[g] for g in keys],
                     ["MVT, original timing", "MVT, human-like timing",
                      "MVT v2, original timing", "MVT v2, human-like timing"],
                     series, colors=[C2, "#f4b49a", C3, "#9ad9c1"])
        ax.set_title(f"{p} s")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=8)
        chance(ax)
    axes[0].set_ylabel("ROC AUC")
    fig.suptitle("Timing stress test on held-out generators")
    bottom_legend(fig, axes[0], ncol=4)
    return fig


FIGURES = [
    ("16_generator_holdout_three", fig_generator_holdout_three),
    ("17_device_holdout", fig_device_holdout),
    ("18_timing_stress", fig_timing_stress),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in FIGURES:
        fig = make()
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")  # vector copy (poster)
        plt.close(fig)
        print(f"wrote {OUT / (name + '.png')}")


if __name__ == "__main__":
    main()
