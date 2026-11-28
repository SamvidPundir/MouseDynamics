"""Render every results figure from the saved JSON files into PNGs and one PDF.

Output: results/figures/*.png and results/figures/results_report.pdf.
All values are read from results/ (and demo/feasibility.json); nothing is
typed in by hand. The feature-direction figure is computed from the raw data
once and cached as results/figures/feature_direction.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
OUT = RES / "figures"

# Reference palette (dataviz skill, light mode), fixed slot order.
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COLOR = {"GBM": C1, "MIM-Net": C2, "MoPE-Net": C3}
GENERATORS = ["gan", "naturalmousemotion", "pyhm", "pynput"]
GEN_LABEL = {"gan": "GAN", "naturalmousemotion": "Natural-\nMouseMotion", "pyhm": "pyHM", "pynput": "pynput"}
DEVICES = ["pc1", "pc2", "pc2_pad", "tel", "vm"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "font.size": 10, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 7,
})


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def mean_of(value):
    if value is None:
        return np.nan
    return value["mean"] if isinstance(value, dict) else float(value)


def sd_of(value):
    return value.get("sd", 0.0) if isinstance(value, dict) else 0.0


def chance(ax, y=0.5, label="chance"):
    ax.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(ax.get_xlim()[1], y, f" {label}", va="center", ha="left", color=INK2, fontsize=8)


def bottom_legend(fig, ax, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))


def keep_complete(labels, *series):
    """Drop groups where any series is missing so bars are always comparable."""
    mask = [all(np.isfinite(np.asarray(v[i], dtype=float)).all() for v in series) for i in range(len(labels))]
    pick = lambda seq: [x for x, m in zip(seq, mask) if m]
    return pick(labels), [pick(v) for v in series], mask


def grouped_bars(ax, groups, series, values, errors=None, colors=None, width=0.8):
    """values[s][g]; errors[s][g] symmetric or (low, high) pairs."""
    n = len(series)
    w = width / n
    x = np.arange(len(groups))
    for i, name in enumerate(series):
        pos = x - width / 2 + w * (i + 0.5)
        vals = np.array(values[i], dtype=float)
        err = None
        if errors is not None and errors[i] is not None:
            e = np.array(errors[i], dtype=float)
            err = e.T if e.ndim == 2 else e
        ax.bar(pos, vals, w, color=colors[i], label=name, edgecolor=SURFACE, linewidth=1.5,
               yerr=err, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_xticks(x, groups)


# ------------------------------------------------------------------ figures
def fig_phase1_test():
    s511 = load("results/section_5_11_summary.json")
    mt_gbm = load("results/multitask_gbm/summary.json")["final_model_phase1_official_test"]
    mt_mim = load("results/multitask_mimnet/seed_0.json")["final_model_phase1_official_test"]
    mope = {}
    for seed_dir in sorted((RES / "mope_all_humans").glob("seed_*")):
        for group in ("moderate_test.json", "advanced_test.json"):
            path = seed_dir / group
            if path.is_file():
                for key, cell in json.loads(path.read_text())["prefix_metrics"].items():
                    mope.setdefault(float(key), []).append(cell["roc_auc"])
    prefixes = [0.5, 1, 2, 5, 10]
    series = {
        "GBM (Phase-1 only)": ([mean_of(s511["gbm_cv"]["phase1_test"][f"{p:g}"]["roc_auc"]) for p in prefixes], C1, "o"),
        "MIM-Net (Phase-1 only)": ([mean_of(s511["mimnet_prefix"]["phase1_test"][f"{p:g}"]["roc_auc"]) for p in prefixes], C2, "s"),
        "MoPE-Net": ([np.mean(mope[p]) if p in mope else np.nan for p in prefixes], C3, "D"),
        "GBM multi-task": ([mt_gbm[f"{p:g}"]["roc_auc_mean"] for p in prefixes], C1, "^"),
        "MIM-Net multi-task (seed 0)": ([mt_mim[f"{p:g}"]["roc_auc"] for p in prefixes], C2, "v"),
    }
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(prefixes))
    for i, (name, (vals, color, marker)) in enumerate(series.items()):
        hollow = "multi-task" in name
        ax.plot(x + (i - 2) * 0.07, vals, marker=marker, ls="none", color=color, label=name,
                markerfacecolor=SURFACE if hollow else color, markeredgewidth=1.6)
    ax.set_xticks(x, [f"{p:g} s" for p in prefixes])
    ax.set_ylim(0.45, 1.03)
    ax.set_xlabel("Prefix length")
    ax.set_ylabel("ROC AUC")
    ax.set_title("Phase-1 official test (15 humans, 30 bots)")
    ax.set_xlim(-0.5, len(prefixes) - 0.5)
    chance(ax)
    bottom_legend(fig, ax, ncol=3)
    return fig


def fig_delbot_failure():
    s511 = load("results/section_5_11_summary.json")
    mope = load("results/mope_delbot/summary.json")["prefix_metrics"]
    prefixes = [0.5, 1, 2, 5, 10]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(prefixes))
    data = {
        "GBM": [s511["gbm_cv"]["delbot"][f"{p:g}"]["roc_auc"] for p in prefixes],
        "MIM-Net": [s511["mimnet_prefix"]["delbot_matched_to_gbm_rows"][f"{p:g}"]["roc_auc"] for p in prefixes],
    }
    mope_vals, mope_sds = [], []
    for p in prefixes:
        cell = mope[f"{float(p)}"]
        mope_vals.append(cell["mean_across_seeds"]["roc_auc"])
        mope_sds.append(np.std([v["roc_auc"] for v in cell["per_seed"].values()]))
    for name, cells in data.items():
        ax.errorbar(x, [mean_of(c) for c in cells], yerr=[sd_of(c) for c in cells], marker="o",
                    color=MODEL_COLOR[name], label=name, capsize=3)
    ax.errorbar(x, mope_vals, yerr=mope_sds, marker="o", color=C3, label="MoPE-Net", capsize=3)
    ax.axvspan(2.5, 4.5, color=GRID, alpha=0.5, zorder=0, lw=0)
    ax.text(3.5, 0.04, "< 50 humans per cell", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(x, [f"{p:g} s" for p in prefixes])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Prefix length")
    ax.set_ylabel("ROC AUC")
    ax.set_title("DELBOT, models trained on Phase-1 only (mean ± sd across seeds)")
    chance(ax)
    ax.legend(loc="upper left", fontsize=9)
    return fig


def feature_direction_table():
    cache = OUT / "feature_direction.csv"
    if cache.is_file():
        import pandas as pd
        return pd.read_csv(cache)
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    from scripts.gbm_pipeline import load_delbot_sessions, load_phase1_sessions, make_feature_table
    phase1 = make_feature_table(load_phase1_sessions(
        ROOT, ["humans_and_moderate_bots", "humans_and_advanced_bots"], split="train"))
    delbot = make_feature_table(load_delbot_sessions(ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz"))
    columns = ["speed_mean_log", "speed_cv", "accel_mean_abs_log", "normalized_jerk", "curvature_mean_log",
               "turning_reversal_rate", "power_law_corr", "submovements_per_s", "micro_movement_fraction",
               "straightness", "dt_cv", "events_per_s"]
    rows = []
    for column in columns:
        row = {"feature": column}
        for name, table in (("phase1", phase1), ("delbot", delbot)):
            t = table[(table.prefix_seconds == 1.0) & table[column].notna()]
            row[name] = roc_auc_score(t.label, t[column])
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(cache, index=False)
    return frame


def fig_feature_direction():
    table = feature_direction_table()
    table = table.reindex((table.phase1 - table.delbot).abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(table))
    for i, (_, row) in enumerate(table.iterrows()):
        ax.plot([row.phase1, row.delbot], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter(table.phase1, y, color=C1, s=55, zorder=2, label="Phase-1", edgecolor=SURFACE, linewidth=1.5)
    ax.scatter(table.delbot, y, color=C2, s=55, zorder=2, label="DELBOT", edgecolor=SURFACE, linewidth=1.5)
    ax.set_yticks(y, table.feature)
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Single-feature ROC AUC at 1 s (> 0.5: higher value = more bot-like)")
    ax.set_title("Feature direction, Phase-1 vs DELBOT")
    ax.legend(loc="lower right")
    return fig


def fig_before_after():
    s511 = load("results/section_5_11_summary.json")
    gbm = load("results/multitask_gbm/summary.json")["generator_holdout"]["v2_task"]
    mim = load("results/multitask_mimnet/seed_0.json")["generator_holdout"]["mimnet_task"]
    prefixes = ["0.5", "1", "2"]

    def after(model, key):
        values = []
        for p in prefixes:
            cells = [model[g]["supervised"].get(p) for g in GENERATORS]
            values.append(np.mean([c[key] for c in cells if c]))
        return values

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, name, before, aft in (
        (axes[0], "GBM", [mean_of(s511["gbm_cv"]["delbot"][p]["roc_auc"]) for p in prefixes], after(gbm, "roc_auc_mean")),
        (axes[1], "MIM-Net", [mean_of(s511["mimnet_prefix"]["delbot_matched_to_gbm_rows"][p]["roc_auc"]) for p in prefixes],
         after(mim, "roc_auc")),
    ):
        grouped_bars(ax, [f"{p} s" for p in prefixes], ["Phase-1 only (all DELBOT)", "Multi-task (held-out generator mean)"],
                     [before, aft], colors=[C1, C2])
        ax.set_title(name + (" (seed 0)" if name == "MIM-Net" else ""))
        ax.set_ylim(0, 1)
        chance(ax)
    axes[0].set_ylabel("ROC AUC on DELBOT")
    fig.suptitle("DELBOT before and after multi-task training")
    bottom_legend(fig, axes[0], ncol=2)
    return fig


def holdout_figure(title, keys, labels, gbm_section, mim_section, metric="roc_auc", ylim=(0, 1), ref=0.5,
                   ref_label="chance", ylabel="ROC AUC"):
    prefixes = ["0.5", "1", "2"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, p in zip(axes, prefixes):
        gv, ge, mv, me = [], [], [], []
        for k in keys:
            gc = gbm_section[k]["supervised"].get(p)
            mc = mim_section[k]["supervised"].get(p) if k in mim_section else None
            gv.append(gc[f"{metric}_mean"] if gc else np.nan)
            ge.append(gc.get(f"{metric}_sd", 0) if gc else 0)
            mv.append(mc[metric] if mc else np.nan)
            if mc and metric == "roc_auc" and "roc_auc_95ci_session_bootstrap" in mc:
                lo, hi = mc["roc_auc_95ci_session_bootstrap"]
                me.append((mc[metric] - lo, hi - mc[metric]))
            else:
                me.append((0, 0))
        shown, (gv, mv), mask = keep_complete(labels, gv, mv)
        ge = [e for e, m in zip(ge, mask) if m]
        me = [e for e, m in zip(me, mask) if m]
        mim_label = "MIM-Net (seed 0, 95% CI)" if metric == "roc_auc" else "MIM-Net (seed 0)"
        grouped_bars(ax, shown, ["GBM (5 seeds, ± sd)", mim_label], [gv, mv], [ge, me], colors=[C1, C2])
        ax.set_title(f"{p} s")
        ax.set_ylim(*ylim)
        ax.tick_params(axis="x", labelsize=8)
        if ref is not None:
            chance(ax, ref, ref_label)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    bottom_legend(fig, axes[0])
    return fig


def fig_generator_holdout():
    gbm = load("results/multitask_gbm/summary.json")["generator_holdout"]["v2_task"]
    mim = load("results/multitask_mimnet/seed_0.json")["generator_holdout"]["mimnet_task"]
    return holdout_figure("Leave-one-generator-out (multi-task models)", GENERATORS,
                          [GEN_LABEL[g] for g in GENERATORS], gbm, mim)


def fig_device_holdout():
    gbm = load("results/multitask_gbm/summary.json")["source_holdout"]["v2_task"]
    mim = load("results/multitask_mimnet/seed_0.json")["source_holdout"]["mimnet_task"]
    keys = [f"delbot:circles_human_{d}" for d in DEVICES]
    return holdout_figure("Leave-one-human-device-out (multi-task models)", keys, DEVICES, gbm, mim)


def fig_threshold_transfer():
    gbm = load("results/multitask_gbm/summary.json")["source_holdout"]["v2_task"]
    mim = load("results/multitask_mimnet/seed_0.json")["source_holdout"]["mimnet_task"]
    keys = [f"delbot:circles_human_{d}" for d in DEVICES]
    return holdout_figure("False-positive rate on a held-out device at the 5%-FPR validation threshold",
                          keys, DEVICES, gbm, mim, metric="fpr_at_5pct_validation_human_threshold",
                          ref=0.05, ref_label="target 5%", ylabel="Human FPR")


def fig_generator_tpr():
    gbm = load("results/multitask_gbm/summary.json")["generator_holdout"]["v2_task"]
    mim = load("results/multitask_mimnet/seed_0.json")["generator_holdout"]["mimnet_task"]
    return holdout_figure("Bot detection rate on a held-out generator at the 5%-FPR validation threshold",
                          GENERATORS, [GEN_LABEL[g] for g in GENERATORS], gbm, mim,
                          metric="tpr_at_5pct_validation_human_threshold", ref=None, ylabel="Bot TPR")


def fig_timing_stress():
    mim = load("results/multitask_mimnet/seed_0.json")["generator_holdout"]["mimnet_task"]
    prefixes = ["0.5", "1", "2"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, p in zip(axes, prefixes):
        clean = [mim[g]["supervised"].get(p, {}).get("roc_auc", np.nan) for g in GENERATORS]
        stress = [mim[g].get("supervised_timing_stress", {}).get(p, {}).get("roc_auc", np.nan) for g in GENERATORS]
        shown, (clean, stress), _ = keep_complete([GEN_LABEL[g] for g in GENERATORS], clean, stress)
        grouped_bars(ax, shown, ["Original bot timing", "Human-like timing"], [clean, stress], colors=[C2, C3])
        ax.set_title(f"{p} s")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=8)
        chance(ax)
    axes[0].set_ylabel("ROC AUC")
    fig.suptitle("Timing stress test, MIM-Net multi-task (seed 0, held-out generator)")
    bottom_legend(fig, axes[0])
    return fig


def fig_schema_ablation():
    holdout = load("results/multitask_gbm/summary.json")["generator_holdout"]
    prefixes = ["0.5", "1", "2"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, p in zip(axes, prefixes):
        vals, errs = [], []
        for schema in ("v1_task", "v2_task"):
            cells = [holdout[schema][g]["supervised"].get(p) for g in GENERATORS]
            vals.append([c["roc_auc_mean"] if c else np.nan for c in cells])
            errs.append([c["roc_auc_sd"] if c else 0 for c in cells])
        shown, vals, mask = keep_complete([GEN_LABEL[g] for g in GENERATORS], *vals)
        errs = [[e for e, m in zip(err, mask) if m] for err in errs]
        grouped_bars(ax, shown, ["With timing features (v1)", "Without timing features (v2)"],
                     vals, errs, colors=[C1, C3])
        ax.set_title(f"{p} s")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=8)
        chance(ax)
    axes[0].set_ylabel("ROC AUC")
    fig.suptitle("GBM feature schema, leave-one-generator-out (5 seeds)")
    bottom_legend(fig, axes[0])
    return fig


def fig_anomaly():
    holdout = load("results/multitask_gbm/summary.json")["generator_holdout"]["v2_task"]
    p = "0.5"
    kinds = [("supervised", "Supervised GBM"), ("human_only_anomaly", "Human-only anomaly"),
             ("combined_max", "Combined (max)")]
    vals, errs = [], []
    for key, _ in kinds:
        cells = [holdout[g].get(key, {}).get(p) for g in GENERATORS]
        vals.append([c["roc_auc_mean"] if c else np.nan for c in cells])
        errs.append([c.get("roc_auc_sd", 0) if c else 0 for c in cells])
    fig, ax = plt.subplots(figsize=(8, 4))
    grouped_bars(ax, [GEN_LABEL[g] for g in GENERATORS], [k[1] for k in kinds], vals, errs, colors=[C1, C3, C2])
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC AUC")
    chance(ax)
    ax.set_title("Supervised vs anomaly score, leave-one-generator-out at 0.5 s (5 seeds)")
    bottom_legend(fig, ax, ncol=3)
    return fig


def fig_mope_adaptation():
    data = load("results/mope_delbot_adaptation/summary.json")["overall_prefix_metrics"]
    prefixes = ["0.5", "1.0", "2.0", "5.0", "10.0"]
    original = [data[p]["original_mean_across_seeds"]["roc_auc"] for p in prefixes]
    adapted = [data[p]["delbot_reference_mean_across_seeds"]["roc_auc"] for p in prefixes]
    fig, ax = plt.subplots(figsize=(8, 4))
    grouped_bars(ax, [f"{float(p):g} s" for p in prefixes],
                 ["Web-human typicality statistics", "DELBOT-human typicality statistics"],
                 [original, adapted], colors=[C3, C1])
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC AUC")
    ax.set_xlabel("Prefix length")
    chance(ax)
    ax.set_title("MoPE-Net on DELBOT, typicality re-normalisation (4 seeds)")
    bottom_legend(fig, ax, ncol=2)
    return fig


def fig_typicality_probe():
    path = RES / "typicality_probe" / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text())
    label = {"A": "A: web humans", "B": "B: + DELBOT humans", "C": "C: A + strokes", "D": "D: B + strokes"}
    colors = {"A": C1, "B": C2, "C": C3, "D": C4}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, dataset, kind, title in ((axes[0], "delbot", "full", "DELBOT held-out humans vs bots"),
                                     (axes[1], "phase1_test", "xy", "Phase-1 test (spatial surprise)")):
        for cond, cs in summary.items():
            prefixes = list(cs[dataset])
            x = np.arange(len(prefixes))
            ax.plot(x, [mean_of(cs[dataset][p][f"{kind}_auc"]) for p in prefixes], marker="o",
                    color=colors[cond], label=f"{label[cond]}, surprise = bot")
            ax.plot(x, [mean_of(cs[dataset][p][f"{kind}_abs_auc"]) for p in prefixes], marker="o", ls="--",
                    color=colors[cond], markerfacecolor=SURFACE, label=f"{label[cond]}, |surprise| = bot")
            ax.set_xticks(x, [f"{float(p):g} s" for p in prefixes])
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.set_xlabel("Prefix length")
        chance(ax)
    axes[0].set_ylabel("ROC AUC")
    seeds = sorted({s for cs in summary.values() for s in cs["seeds"]})
    fig.suptitle(f"Typicality-only probe of the GRU motor prior (seed {', '.join(map(str, seeds))}; "
                 f"conditions run: {', '.join(summary)})")
    bottom_legend(fig, axes[0], ncol=2)
    return fig


def fig_demo_feasibility():
    data = load("demo/feasibility.json")["phase1_test_windows"]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    windows = list(next(iter(data.values())))
    series = list(data)
    grouped_bars(ax, [f"{w} s" for w in windows], [s.upper() if s == "gbm" else "MIM-Net" for s in series],
                 [[data[s][w]["auc"] for w in windows] for s in series],
                 colors=[MODEL_COLOR["GBM" if s == "gbm" else "MIM-Net"] for s in series], width=0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC AUC")
    ax.set_xlabel("Sliding window length")
    chance(ax)
    ax.set_title("Live-demo GBM scoring on Phase-1 test sliding windows")
    return fig


def _ablation_panel(ax, directory, title, key):
    reports = {p.stem: json.loads(p.read_text()) for p in directory.glob("*.json")} if directory.is_dir() else {}
    fusions = [("raw", "Raw encoder@only"), ("engineered", "Engineered@encoder only"),
               ("gated", "Gated fusion"), ("concat", "Concatenation")]
    values, errors = [], []
    for cls in ("cls", "nocls"):
        v, e = [], []
        for fusion, _ in fusions:
            r = reports.get(f"{fusion}_{cls}")
            done = r is not None and r.get(key) is not None and len(r["folds"]) == r["n_folds"]
            v.append(r[key] if done else np.nan)
            e.append((r[key] - r[key + "_95ci"][0], r[key + "_95ci"][1] - r[key]) if done else (0, 0))
        values.append(v)
        errors.append(e)
    grouped_bars(ax, [label.replace("@", chr(10)) for _, label in fusions], ["With CLS token", "Without CLS token"],
                 values, errors, colors=[C2, C1], width=0.7)
    for i, series in enumerate(values):
        for j, value in enumerate(series):
            if np.isfinite(value):
                top = value + errors[i][j][1]
                ax.text(j - 0.35 + 0.35 * (i + 0.5), top + 0.012, f"{value:.3f}", ha="center",
                        fontsize=7.5, color=INK)
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="x", labelsize=8)
    chance(ax)


def fig_mimnet_ablation():
    directory = RES / "mimnet_ablation_frac15_xdomain"
    if not directory.is_dir() or not any(directory.glob("*.json")):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), sharey=True)
    _ablation_panel(axes[0], directory, "Trained & Tested on Same domain", "mean_auc")
    _ablation_panel(axes[1], directory, "Trained and Tested on Different Domains", "delbot_mean_auc")
    axes[0].set_ylabel("ROC AUC")
    fig.suptitle("Transformer Ablation Study", fontsize=13)
    bottom_legend(fig, axes[0], ncol=2)
    return fig


FIGURES = [
    ("01_phase1_test", fig_phase1_test),
    ("02_delbot_phase1_only", fig_delbot_failure),
    ("03_feature_direction", fig_feature_direction),
    ("04_delbot_before_after", fig_before_after),
    ("05_generator_holdout_auc", fig_generator_holdout),
    ("06_generator_holdout_tpr", fig_generator_tpr),
    ("07_device_holdout_auc", fig_device_holdout),
    ("08_device_threshold_fpr", fig_threshold_transfer),
    ("09_timing_stress_mimnet", fig_timing_stress),
    ("10_gbm_schema_ablation", fig_schema_ablation),
    ("11_gbm_anomaly", fig_anomaly),
    ("12_mope_adaptation", fig_mope_adaptation),
    ("13_typicality_probe", fig_typicality_probe),
    ("14_demo_feasibility", fig_demo_feasibility),
    ("15_mimnet_ablation", fig_mimnet_ablation),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT / "results_report.pdf"
    with PdfPages(pdf_path) as pdf:
        cover = plt.figure(figsize=(11, 4))
        cover.text(0.05, 0.6, "Mouse-Dynamics Bot Detection", fontsize=24, family="serif")
        cover.text(0.05, 0.45, "Results figures", fontsize=14, color=INK2)
        pdf.savefig(cover)
        plt.close(cover)
        for name, make in FIGURES:
            try:
                fig = make()
            except (FileNotFoundError, KeyError) as error:
                print(f"skip {name}: {error!r}")
                continue
            if fig is None:
                print(f"skip {name}: no data")
                continue
            fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {name}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
