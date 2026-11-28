"""
analyze_trajectories.py

Human vs Bot mouse-trajectory analysis, built on trajectory_features.py.

USAGE
-----
1) Demo mode (what you have right now: a single sample session, no label)
   Inspect the extracted features / distributions for one file:

       python analyze_trajectories.py --demo mouse_movements.json

2) Comparison mode (once you have labeled sessions)
   Put each group's session JSON files in its own folder, one file per
   session, all following the same schema as mouse_movements.json:

       data/
         human/
           session_0001.json
           session_0002.json
           ...
         bot/
           session_0001.json
           session_0002.json
           ...

   Then run:

   python scripts/analyze_trajectories.py --human_dir runs/staged_phase1_moderate/train/human --bot_dir runs/staged_phase1_moderate/train/bot --out results/humans_vs_moderate_bots/train

   This computes, for each of the 5 features (speed, direction, angular
   change, curvature, acceleration) and jitter:
     - overlaid Human vs Bot histograms  -> results/humans_vs_moderate_bots/train/plots/<feature>.png
     - KL divergence KL(Human || Bot) and Jensen-Shannon distance
     - saved to results/humans_vs_moderate_bots/train/kl_js_summary.csv

   Angular-change and direction are circular; KL/JS is still computed on
   their histograms, which is a reasonable first pass. If you want proper
   circular statistics later, swap in a von Mises-based comparison.

WHY features are computed per-trajectory, not on pooled points
----------------------------------------------------------------
Speed/accel/curvature depend on sampling rate and trajectory length. If we
concatenated all raw (x, y, t) points across sessions before differencing,
we'd compute nonsense deltas across session boundaries and let long/short
or fast/slow-sampled sessions dominate the pooled distribution. Instead we
compute features within each session, then pool the *feature values*
across sessions of the same label.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, NullLocator, SymmetricalLogLocator
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from features.trajectory_features import (
    TrajectoryFeatures,
    features_from_dir,
    features_from_file,
)

FEATURES = ["speed", "direction", "angular_change", "curvature", "acceleration", "jitter"]

# speed/curvature/acceleration/jitter are heavy-tailed, right-skewed magnitudes
# (mostly near-zero with a long thin tail of extreme values). Displaying them
# on a plain linear x-axis either compresses the whole real distribution into
# one bin (if not winsorized) or, if binned by quantile instead, can collapse
# a real near-zero spike into a bin so thin it's visually invisible even
# though its probability mass is correct. The fix used here is a SYMLOG
# x-axis on the plot (linear near zero, log-scaled further out) with
# ordinary equal-width bins underneath -- this doesn't change the KL/JS
# numbers at all (those still use plain equal-width winsorized bins), it only
# changes how the same bins are drawn so both the near-zero cluster and the
# tail are visible at once. direction/angular_change are bounded circular
# quantities [-pi,pi], not heavy-tailed, so they stay on a linear axis.
SYMLOG_FEATURES = {"speed", "curvature", "acceleration", "jitter"}

FEATURE_META_RAW = {
    "speed": ("Speed", "px / s"),
    "direction": ("Movement direction", "radians"),
    "angular_change": ("Angular change", "radians"),
    "curvature": ("Curvature", "1 / px"),
    "acceleration": ("Acceleration", "px / s^2"),
    "jitter": ("Jitter (deviation from smoothed path)", "px"),
}

FEATURE_META_NORM = {
    # direction/angular_change are angles -- isotropic coordinate normalization
    # doesn't change their units, only speed/curvature/jitter/acceleration
    # (which depend on absolute distance) become scale-relative.
    "speed": ("Speed", "screen-widths / s"),
    "direction": ("Movement direction", "radians"),
    "angular_change": ("Angular change", "radians"),
    "curvature": ("Curvature", "1 / screen-width"),
    "acceleration": ("Acceleration", "screen-widths / s^2"),
    "jitter": ("Jitter (deviation from smoothed path)", "screen-widths"),
}

# module-level default; overwritten in main() based on --normalize
FEATURE_META = FEATURE_META_NORM


def pool_feature(feature_list: list[TrajectoryFeatures], name: str) -> np.ndarray:
    """Concatenate one feature's values across all trajectories of a group."""
    arrays = [getattr(f, name) for f in feature_list if getattr(f, name).size > 0]
    return np.concatenate(arrays) if arrays else np.array([])


def winsorize_pair(p_samples: np.ndarray, q_samples: np.ndarray, pct: float = 1.0):
    """
    Clip both samples to the [pct, 100-pct] percentile range of their POOLED
    values. This must use pooled (not per-group) percentiles: clipping each
    group to its own percentiles would re-center them independently and can
    hide a real difference between groups. pct=0 disables winsorizing.
    """
    if pct <= 0 or p_samples.size == 0 or q_samples.size == 0:
        return p_samples, q_samples
    pooled = np.concatenate([p_samples, q_samples])
    lo, hi = np.percentile(pooled, [pct, 100 - pct])
    return np.clip(p_samples, lo, hi), np.clip(q_samples, lo, hi)


def build_bin_edges(pooled: np.ndarray, bins: int, log_scale: bool = False) -> np.ndarray:
    """Build shared edges for KL/JS computation and plotting.

    Symlog plots need geometric edges for heavy-tailed features; linear edges
    become visually uneven after the axis transformation. Zero is kept in its
    own first interval for non-negative features, while signed features use
    mirrored geometric intervals around zero.
    """
    lo, hi = pooled.min(), pooled.max()
    if lo == hi:
        return np.array([lo, hi + 1e-9])
    if log_scale:
        negative = pooled[pooled < 0]
        positive = pooled[pooled > 0]
        if negative.size == 0:
            if positive.size == 0:
                return np.array([0.0, 1e-9])
            positive_edges = np.geomspace(positive.min(), positive.max(), max(bins - 1, 1))
            return np.unique(np.concatenate(([0.0], positive_edges)))
        if positive.size == 0:
            negative_edges = -np.geomspace(abs(negative).max(), abs(negative).min(), max(bins - 1, 1))
            return np.unique(np.concatenate((negative_edges, [0.0])))

        side_bins = max((bins - 1) // 2, 1)
        negative_edges = -np.geomspace(abs(negative).max(), abs(negative).min(), side_bins)
        positive_edges = np.geomspace(positive.min(), positive.max(), side_bins)
        return np.unique(np.concatenate((negative_edges, [0.0], positive_edges)))
    return np.linspace(lo, hi, bins + 1)


def kl_js_divergence(
    p_samples: np.ndarray,
    q_samples: np.ndarray,
    bins: int = 60,
    winsorize_pct: float = 1.0,
    log_scale: bool = False,
):
    """
    Build shared bin edges over the combined (winsorized) range of both
    samples, normalize to probability distributions (with a small epsilon
    smoothing to avoid zero bins), and return (KL(P||Q), JS distance).

    Values are winsorized against pooled percentiles first (see
    winsorize_pair) so a handful of extreme outliers in one feature (e.g.
    acceleration spikes from near-zero dt) don't stretch that feature's bin
    range and mechanically deflate its divergence relative to a
    cleaner-tailed feature -- which would make cross-feature "importance"
    comparisons unfair.
    """
    if p_samples.size == 0 or q_samples.size == 0:
        return np.nan, np.nan

    p_samples, q_samples = winsorize_pair(p_samples, q_samples, pct=winsorize_pct)
    pooled = np.concatenate([p_samples, q_samples])
    edges = build_bin_edges(pooled, bins, log_scale=log_scale)

    p_hist, _ = np.histogram(p_samples, bins=edges, density=False)
    q_hist, _ = np.histogram(q_samples, bins=edges, density=False)

    eps = 1e-8
    p = p_hist.astype(np.float64) + eps
    q = q_hist.astype(np.float64) + eps
    p /= p.sum()
    q /= q.sum()

    kl = entropy(p, q)  # KL(P || Q), natural log (nats)
    js = jensenshannon(p, q)  # this is a distance (sqrt of JS divergence), base-e
    return float(kl), float(js)


def to_probability_hist(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin heights as true probabilities: each in [0,1], summing to 1 across
    bins (unlike matplotlib's density=True, which normalizes by bin width so
    heights can exceed 1 and don't sum to 1)."""
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    return counts / total if total > 0 else counts.astype(np.float64)


def plot_overlaid_hist(human_vals, bot_vals, feature_name, out_path, bins=60, winsorize_pct: float = 1.0):
    label, unit = FEATURE_META[feature_name]
    fig, ax = plt.subplots(figsize=(8, 5))

    # winsorize BEFORE picking bin edges -- same reasoning as kl_js_divergence:
    # a few extreme outliers (e.g. near-zero-dt speed/accel spikes) would
    # otherwise stretch the axis so far that the entire real distribution
    # collapses into one bin near zero.
    human_vals, bot_vals = winsorize_pair(human_vals, bot_vals, pct=winsorize_pct)
    pooled = np.concatenate([v for v in (human_vals, bot_vals) if v.size])
    edges = build_bin_edges(pooled, bins, log_scale=feature_name in SYMLOG_FEATURES)
    centers = (edges[:-1] + edges[1:]) / 2
    # Per-bin widths, not a single scalar: build_bin_edges uses geomspace for
    # symlog features, so bin gaps are NOT uniform. A single (edges[1]-edges[0])
    # width mis-sizes every other bar -- near-invisible near zero for
    # positive-only features (jitter/curvature), or enormous for signed
    # mirrored-geometric features (acceleration), depending on where that
    # first gap happens to fall.
    widths = np.diff(edges) * 0.9

    if human_vals.size:
        h_prob = to_probability_hist(human_vals, edges)
        ax.bar(centers, h_prob, width=widths, alpha=0.55, label="Human", color="#3b82f6")
    if bot_vals.size:
        b_prob = to_probability_hist(bot_vals, edges)
        ax.bar(centers, b_prob, width=widths, alpha=0.55, label="Bot", color="#ef4444")

    is_symlog = feature_name in SYMLOG_FEATURES
    if is_symlog:
        # linear-scale bins, but a symlog x-AXIS: expands the near-zero region
        # (where most of the mass sits for these features) while still fitting
        # the long tail on the same plot, without changing the underlying bins
        # used for KL/JS at all -- this only changes how they're drawn.
        span = pooled.max() - pooled.min()
        linthresh = max(span * 0.01, 1e-9)
        ax.set_xscale("symlog", linthresh=linthresh)
        ax.xaxis.set_major_locator(SymmetricalLogLocator(linthresh=linthresh, base=10))
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", which="major", pad=6)
        if feature_name == "acceleration":
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    ax.set_title(f"{label}: Human vs Bot")
    ax.set_xlabel(unit, labelpad=16)
    ax.set_ylabel("probability")
    ax.legend()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(df: pd.DataFrame, out_path: Path):
    """Bar chart ranking features by JS distance -- the metric to use for
    cross-feature 'which one separates human/bot best' comparisons, since
    it's bounded [0,1] and symmetric, unlike raw KL."""
    ranked = df.sort_values("JS_distance", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(ranked["feature"], ranked["JS_distance"], color="#10b981")
    ax.set_xlabel("Jensen-Shannon distance (0-1, higher = more separable)")
    ax.set_title("Feature importance: Human vs Bot separability")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_comparison(
    human_dir: str, bot_dir: str, out_dir: str, min_dt_ms: float, bins: int,
    winsorize_pct: float = 1.0, normalize: str = "session",
    screen_width: float | None = None, screen_height: float | None = None,
):
    out_dir = Path(out_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading human sessions from {human_dir} (coordinate normalize='{normalize}') ...")
    human_feats = features_from_dir(
        human_dir, min_dt_ms=min_dt_ms, normalize=normalize,
        screen_width=screen_width, screen_height=screen_height,
    )
    print(f"  {len(human_feats)} human sessions parsed")

    print(f"Loading bot sessions from {bot_dir} (coordinate normalize='{normalize}') ...")
    bot_feats = features_from_dir(
        bot_dir, min_dt_ms=min_dt_ms, normalize=normalize,
        screen_width=screen_width, screen_height=screen_height,
    )
    print(f"  {len(bot_feats)} bot sessions parsed")

    rows = []
    for feat_name in FEATURES:
        h_vals = pool_feature(human_feats, feat_name)
        b_vals = pool_feature(bot_feats, feat_name)

        log_scale = feat_name in SYMLOG_FEATURES
        kl_hb, js = kl_js_divergence(
            h_vals, b_vals, bins=bins, winsorize_pct=winsorize_pct, log_scale=log_scale
        )
        kl_bh, _ = kl_js_divergence(
            b_vals, h_vals, bins=bins, winsorize_pct=winsorize_pct, log_scale=log_scale
        )

        plot_path = plots_dir / f"{feat_name}.png"
        plot_overlaid_hist(h_vals, b_vals, feat_name, plot_path, bins=bins, winsorize_pct=winsorize_pct)

        rows.append({
            "feature": feat_name,
            "n_human_points": h_vals.size,
            "n_bot_points": b_vals.size,
            "human_mean": np.mean(h_vals) if h_vals.size else np.nan,
            "bot_mean": np.mean(b_vals) if b_vals.size else np.nan,
            "human_std": np.std(h_vals) if h_vals.size else np.nan,
            "bot_std": np.std(b_vals) if b_vals.size else np.nan,
            "KL(human||bot)": kl_hb,
            "KL(bot||human)": kl_bh,
            "JS_distance": js,
            "plot": str(plot_path),
        })
        print(f"  [{feat_name}] KL(H||B)={kl_hb:.4f}  KL(B||H)={kl_bh:.4f}  JS={js:.4f}")

    df = pd.DataFrame(rows).sort_values("JS_distance", ascending=False).reset_index(drop=True)
    df.insert(0, "rank_by_JS", np.arange(1, len(df) + 1))
    csv_path = out_dir / "kl_js_summary.csv"
    df.to_csv(csv_path, index=False)

    importance_path = plots_dir / "feature_importance.png"
    plot_feature_importance(df, importance_path)

    print(f"\nRanked by JS distance (most to least separable):")
    print(df[["rank_by_JS", "feature", "JS_distance", "KL(human||bot)"]].to_string(index=False))
    print(f"\nSaved summary: {csv_path}")
    print(f"Saved plots to: {plots_dir}/  (including feature_importance.png)")
    return df


def run_demo(file_path: str, normalize: str = "session", screen_width: float | None = None, screen_height: float | None = None):
    """Single-session inspection: no Human/Bot label needed. Useful to sanity-check
    parsing and feature extraction on one file (e.g. the sample you shared) before
    you have two labeled groups to compare."""
    feats = features_from_file(file_path, normalize=normalize, screen_width=screen_width, screen_height=screen_height)
    print(f"Session: {feats.session_id}  (coordinate normalize='{normalize}')")
    print(f"Raw points (after cleaning): {feats.n_points}")
    for name in FEATURES:
        vals = getattr(feats, name)
        label, unit = FEATURE_META[name]
        if vals.size == 0:
            print(f"  {label:35s}: no data")
            continue
        print(
            f"  {label:35s}: n={vals.size:5d}  "
            f"mean={vals.mean():10.4f}  std={vals.std():10.4f}  "
            f"min={vals.min():10.4f}  max={vals.max():10.4f}   [{unit}]"
        )

    out_dir = Path("demo_plots")
    out_dir.mkdir(exist_ok=True)
    for name in FEATURES:
        vals = getattr(feats, name)
        if vals.size == 0:
            continue
        label, unit = FEATURE_META[name]
        lo, hi = np.percentile(vals, [1, 99])  # winsorize for the plot axis; same reasoning as comparison mode
        vals_clipped = np.clip(vals, lo, hi) if lo < hi else vals
        edges = build_bin_edges(vals_clipped, 50, log_scale=name in SYMLOG_FEATURES)
        centers = (edges[:-1] + edges[1:]) / 2
        widths = np.diff(edges) * 0.9  # per-bin width -- see plot_overlaid_hist for why
        probs = to_probability_hist(vals_clipped, edges)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(centers, probs, width=widths, color="#3b82f6", alpha=0.85)
        is_symlog = name in SYMLOG_FEATURES
        if is_symlog:
            span = vals_clipped.max() - vals_clipped.min()
            linthresh = max(span * 0.01, 1e-9)
            ax.set_xscale("symlog", linthresh=linthresh)
            if name == "acceleration":
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_title(f"{label} — session {feats.session_id}")
        ax.set_xlabel(unit)
        ax.set_ylabel("probability")
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=150)
        plt.close(fig)
    print(f"\nSaved per-feature histograms to {out_dir}/")


def main():
    global FEATURE_META
    ap = argparse.ArgumentParser(description="Human vs Bot mouse trajectory analysis")
    ap.add_argument("--demo", metavar="FILE", help="Inspect features for a single session file")
    ap.add_argument("--human_dir", help="Directory of human session JSON files")
    ap.add_argument("--bot_dir", help="Directory of bot session JSON files")
    ap.add_argument("--out", default="results", help="Output directory for comparison mode")
    ap.add_argument("--min_dt_ms", type=float, default=1.0, help="Drop points closer together than this (ms)")
    ap.add_argument("--bins", type=int, default=60, help="Histogram bins for KL/JS + plots")
    ap.add_argument(
        "--winsorize_pct", type=float, default=1.0,
        help="Clip each feature to [pct, 100-pct] percentile (pooled human+bot) before "
             "computing KL/JS, so outlier-heavy features (e.g. acceleration) aren't "
             "unfairly deflated relative to clean features when ranking importance. "
             "Set to 0 to disable.",
    )
    ap.add_argument(
        "--normalize", choices=["session", "viewport", "none"], default="session",
        help="Coordinate normalization before feature extraction. 'session' (default): "
             "isotropic per-session bounding-box normalization to ~[0,1], preserves angles. "
             "'viewport': x/screen_width, y/screen_height (requires --screen_width/--screen_height "
             "or per-session values; not isotropic). 'none': raw pixel coordinates.",
    )
    ap.add_argument("--screen_width", type=float, default=None, help="Required if --normalize=viewport")
    ap.add_argument("--screen_height", type=float, default=None, help="Required if --normalize=viewport")
    args = ap.parse_args()

    FEATURE_META = FEATURE_META_RAW if args.normalize == "none" else FEATURE_META_NORM

    if args.demo:
        run_demo(args.demo, normalize=args.normalize, screen_width=args.screen_width, screen_height=args.screen_height)
    elif args.human_dir and args.bot_dir:
        run_comparison(
            args.human_dir, args.bot_dir, args.out, args.min_dt_ms, args.bins, args.winsorize_pct,
            normalize=args.normalize, screen_width=args.screen_width, screen_height=args.screen_height,
        )
    else:
        ap.error("Provide either --demo FILE, or both --human_dir and --bot_dir")


if __name__ == "__main__":
    main()