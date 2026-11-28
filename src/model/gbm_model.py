"""
Kinematic-feature + LightGBM bot detector.

Design goal: maximize cross-dataset generalization using ONLY raw mouse
(x, y, t) streams. Every feature below is:
  - causal (uses only events up to the prefix cutoff),
  - rotation-invariant (no raw dx/dy; only magnitudes, angles, curvature),
  - scale-robust (log1p / asinh transforms with FIXED global constants,
    never per-session statistics, to avoid leaking session-level info
    and to avoid baking in one deployment population's pixel scale),
  - grounded in established motor-control / mouse-dynamics literature
    (see per-function docstrings).

This deliberately REPLACES MoPE-Net's learned motor prior as the primary
decision signal. MoPE-Net's typicality score, if you still have a
calibrated checkpoint, can be appended as ONE extra column (see
`attach_external_score`) so LightGBM learns how much to trust it
conditioned on everything else, rather than trusting it unconditionally.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Fixed, dataset-independent normalization constants.
# Do NOT replace these with per-session or per-dataset statistics --
# that reintroduces the leakage pattern that broke MoPE-Net.
# ----------------------------------------------------------------------
MICRO_MOVEMENT_PX = 3.0          # physiological tremor threshold
PAUSE_MS = 100.0                 # inter-event pause / correction threshold
MIN_DT_S = 1e-4                  # floor to avoid divide-by-zero
SPEED_PEAK_PROMINENCE = 0.15     # fraction of local max speed for submovement peaks

PREFIX_GRID_S = (0.5, 1.0, 2.0, 5.0, 10.0)


# ----------------------------------------------------------------------
# Low-level causal kinematics (all rotation-invariant: magnitudes/angles
# only, never raw dx/dy)
# ----------------------------------------------------------------------
def _derivatives(x: np.ndarray, y: np.ndarray, t: np.ndarray):
    dt = np.diff(t, prepend=t[0])
    dt = np.clip(dt, MIN_DT_S, None)
    dt[0] = dt[1] if len(dt) > 1 else MIN_DT_S

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    dx[0] = 0.0
    dy[0] = 0.0

    speed = np.hypot(dx, dy) / dt                       # rotation-invariant
    heading = np.arctan2(dy, dx)
    turning = np.diff(heading, prepend=heading[0])
    turning = (turning + np.pi) % (2 * np.pi) - np.pi    # wrap to [-pi, pi]
    turning[0] = 0.0

    accel = np.diff(speed, prepend=speed[0]) / dt
    jerk = np.diff(accel, prepend=accel[0]) / dt

    # Signed curvature magnitude via the standard planar formula
    # kappa = |x'y'' - y'x''| / (x'^2 + y'^2)^1.5, finite-differenced.
    vx, vy = dx / dt, dy / dt
    ax = np.diff(vx, prepend=vx[0]) / dt
    ay = np.diff(vy, prepend=vy[0]) / dt
    denom = np.clip((vx ** 2 + vy ** 2) ** 1.5, 1e-6, None)
    curvature = np.abs(vx * ay - vy * ax) / denom

    step_dist = np.hypot(dx, dy)
    return dict(
        dt=dt, speed=speed, accel=accel, jerk=jerk,
        turning=turning, curvature=curvature, step_dist=step_dist,
    )


def _submovement_count(speed: np.ndarray) -> int:
    """
    Count local speed maxima exceeding a relative prominence threshold.
    Standard submovement-segmentation approach (Meyer et al., 1988;
    Fitts'-law-related movement-unit decomposition).
    """
    if len(speed) < 3:
        return 0
    peak_floor = speed.max() * SPEED_PEAK_PROMINENCE
    is_peak = (speed[1:-1] > speed[:-2]) & (speed[1:-1] > speed[2:]) & (speed[1:-1] > peak_floor)
    return int(is_peak.sum())


def _power_law_conformity(speed: np.ndarray, curvature: np.ndarray) -> float:
    """
    Correlation between log(speed) and log(curvature). Human curved
    movements approximately follow the 1/3-power law (Lacquaniti,
    Terzuolo & Viviani, 1983): angular velocity ~ curvature^(1/3).
    A physiological, task- and pipeline-independent motor signature.
    Returns NaN if insufficient curved motion to evaluate.
    """
    mask = (speed > 1e-3) & (curvature > 1e-6)
    if mask.sum() < 5:
        return np.nan
    return float(np.corrcoef(np.log(speed[mask]), np.log(curvature[mask]))[0, 1])


def _normalized_jerk(jerk: np.ndarray, speed: np.ndarray, duration_s: float) -> float:
    """
    Dimensionless jerk score (Hogan & Sternad, 2009), a canonical
    movement-smoothness metric from motor-control literature.
    Lower = smoother/more automatic; very low values are a classic
    too-smooth bot indicator. log1p'd for heavy-tail robustness.
    """
    if duration_s <= 0 or speed.max() <= 1e-6:
        return np.nan
    raw = np.sqrt(np.mean(jerk ** 2)) * (duration_s ** 2.5) / speed.max()
    return float(np.log1p(abs(raw)))


def _rolling_cv(dt: np.ndarray) -> float:
    """Coefficient of variation of inter-event intervals. Catches
    collector-regular / timer-driven bots independent of any learned
    prior."""
    if len(dt) < 3 or dt.mean() <= 0:
        return np.nan
    return float(dt.std() / dt.mean())


def _straightness(x: np.ndarray, y: np.ndarray) -> float:
    """Rolling path efficiency over the given (already-windowed) slice.
    Computed only within the prefix window, never over the full
    session, to stay causal and avoid full-session-summary leakage."""
    if len(x) < 2:
        return np.nan
    net = np.hypot(x[-1] - x[0], y[-1] - y[0])
    path = np.hypot(np.diff(x), np.diff(y)).sum()
    return float(net / path) if path > 1e-6 else np.nan


# ----------------------------------------------------------------------
# Per-prefix feature extraction
# ----------------------------------------------------------------------
def extract_kinematic_features(x: np.ndarray, y: np.ndarray, t: np.ndarray,
                                prefix_seconds: float | None = None) -> dict[str, float]:
    """
    Compute the full rotation/scale-invariant kinematic feature vector
    over events with t <= t[0] + prefix_seconds (causal: no information
    from beyond the cutoff is used).
    """
    x, y, t = (
        np.asarray(values, dtype=np.float64)
        for values in (x, y, t)
    )
    if x.ndim != 1 or y.ndim != 1 or t.ndim != 1:
        raise ValueError("x, y, and t must be one-dimensional arrays")
    if not (len(x) == len(y) == len(t)):
        raise ValueError("x, y, and t must have identical lengths")
    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.isfinite(t).all()
    ):
        raise ValueError("Trajectory coordinates and timestamps must be finite")
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        raise ValueError("Trajectory timestamps must be strictly increasing")
    if prefix_seconds is not None:
        if not np.isfinite(prefix_seconds) or prefix_seconds <= 0:
            raise ValueError("prefix_seconds must be finite and positive")
        if len(t) == 0 or t[-1] - t[0] < prefix_seconds:
            return {"n_events": 0, "valid": False}
    if prefix_seconds is not None:
        cutoff = t[0] + prefix_seconds
        mask = t <= cutoff
        x, y, t = x[mask], y[mask], t[mask]

    n = len(x)
    if n < 3:
        return {"n_events": n, "valid": False}

    d = _derivatives(x, y, t)
    duration = float(t[-1] - t[0])
    micro_mask = d["step_dist"] < MICRO_MOVEMENT_PX
    pause_mask = d["dt"] * 1000.0 > PAUSE_MS

    feats = {
        "n_events": n,
        "valid": True,
        "duration_s": duration,
        "events_per_s": n / max(duration, MIN_DT_S),

        # --- speed ---
        "speed_mean_log": float(np.log1p(d["speed"].mean())),
        "speed_std_log": float(np.log1p(d["speed"].std())),
        "speed_cv": float(d["speed"].std() / max(d["speed"].mean(), 1e-6)),
        "speed_p95_log": float(np.log1p(np.percentile(d["speed"], 95))),
        "speed_skew": float(_safe_skew(d["speed"])),

        # --- acceleration ---
        "accel_mean_abs_log": float(np.log1p(np.abs(d["accel"]).mean())),
        "accel_std_log": float(np.log1p(d["accel"].std())),

        # --- jerk / smoothness (Hogan & Sternad, 2009) ---
        "normalized_jerk": _normalized_jerk(d["jerk"], d["speed"], duration),
        "jerk_mean_abs_log": float(np.log1p(np.abs(d["jerk"]).mean())),

        # --- curvature / turning (rotation-invariant) ---
        "curvature_mean_log": float(np.log1p(d["curvature"].mean())),
        "curvature_var_log": float(np.log1p(d["curvature"].var())),
        "turning_abs_mean": float(np.abs(d["turning"]).mean()),
        "turning_std": float(d["turning"].std()),
        "turning_reversal_rate": float(
            np.mean(np.sign(d["turning"][1:]) != np.sign(d["turning"][:-1]))
        ) if n > 2 else np.nan,

        # --- 1/3-power-law conformity (Lacquaniti et al., 1983) ---
        "power_law_corr": _power_law_conformity(d["speed"], d["curvature"]),

        # --- submovements (Meyer et al., 1988) ---
        "submovement_count": _submovement_count(d["speed"]),
        "submovements_per_s": _submovement_count(d["speed"]) / max(duration, MIN_DT_S),

        # --- tremor / micro-movement ---
        "micro_movement_fraction": float(micro_mask.mean()),

        # --- timing regularity ---
        "dt_cv": _rolling_cv(d["dt"]),
        "pause_fraction": float(pause_mask.mean()),
        "pause_rate_per_s": float(pause_mask.sum() / max(duration, MIN_DT_S)),

        # --- path efficiency (windowed, not full-session) ---
        "straightness": _straightness(x, y),
    }
    for name, value in feats.items():
        if isinstance(value, (float, np.floating)) and np.isinf(value):
            raise ValueError(f"Feature {name!r} is infinite")
    return feats


def _safe_skew(values: np.ndarray) -> float:
    s = values.std()
    if s < 1e-9:
        return 0.0
    return float(np.mean(((values - values.mean()) / s) ** 3))


# ----------------------------------------------------------------------
# Table builder across many sessions x prefixes
# ----------------------------------------------------------------------
def build_feature_table(sessions: dict[str, pd.DataFrame],
                         labels: dict[str, int],
                         prefix_grid=PREFIX_GRID_S) -> pd.DataFrame:
    """
    sessions: {session_id: DataFrame with columns ['x', 'y', 't']}
    labels:   {session_id: 0 (human) / 1 (bot)}
    """
    if not sessions:
        raise ValueError("At least one session is required")
    if not prefix_grid or any(
        not np.isfinite(prefix) or prefix <= 0 for prefix in prefix_grid
    ):
        raise ValueError("prefix_grid must contain finite positive durations")

    rows = []
    for session_id, df in sessions.items():
        if session_id not in labels:
            raise ValueError(f"Missing label for session {session_id!r}")
        if labels[session_id] not in (0, 1):
            raise ValueError(f"Session {session_id!r} has a non-binary label")
        missing_columns = {"x", "y", "t"} - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"Session {session_id!r} is missing columns {sorted(missing_columns)}"
            )
        for prefix in prefix_grid:
            feats = extract_kinematic_features(
                df["x"].to_numpy(), df["y"].to_numpy(), df["t"].to_numpy(),
                prefix_seconds=prefix,
            )
            if not feats.get("valid", False):
                continue
            feats["session_id"] = session_id
            feats["prefix_seconds"] = prefix
            feats["label"] = labels.get(session_id)
            rows.append(feats)
    if not rows:
        raise ValueError("No sessions have enough events for any requested prefix")
    return pd.DataFrame(rows)


def attach_external_score(table: pd.DataFrame, scores: dict[tuple[str, float], float],
                           column_name: str = "mope_typicality") -> pd.DataFrame:
    """Optionally fold in MoPE-Net's typicality score as ONE extra
    LightGBM feature -- not as the decision itself. scores keyed by
    (session_id, prefix_seconds)."""
    table = table.copy()
    table[column_name] = table.apply(
        lambda r: scores.get((r["session_id"], r["prefix_seconds"]), np.nan), axis=1
    )
    return table


# ----------------------------------------------------------------------
# LightGBM training
# ----------------------------------------------------------------------
FEATURE_COLUMNS = [
    "prefix_seconds", "events_per_s", "speed_mean_log", "speed_std_log", "speed_cv", "speed_p95_log",
    "speed_skew", "accel_mean_abs_log", "accel_std_log", "normalized_jerk",
    "jerk_mean_abs_log", "curvature_mean_log", "curvature_var_log",
    "turning_abs_mean", "turning_std", "turning_reversal_rate", "power_law_corr",
    "submovement_count", "submovements_per_s", "micro_movement_fraction",
    "dt_cv", "pause_fraction", "pause_rate_per_s", "straightness",
]

# Event-timing statistics mostly reflect the recording pipeline / generator
# emit rate (fixed ~14-16 ms bot ticks vs irregular human events), and an
# attacker can randomize them trivially. Within-DELBOT CV lost only ~0.01 AUC
# without them, so schema v2 excludes them from the deployable feature set.
TIMING_ARTIFACT_COLUMNS = ["events_per_s", "dt_cv", "pause_fraction", "pause_rate_per_s"]
FEATURE_COLUMNS_V2 = [c for c in FEATURE_COLUMNS if c not in TIMING_ARTIFACT_COLUMNS]

# Interaction task of a session. The direction of several kinematic effects
# flips between tasks (web browsing vs circle drawing), so multi-task models
# receive the task as a categorical feature. Codes are append-only.
TASK_COLUMN = "task_code"
TASK_CODES = {"web_phase1": 0, "circle_delbot": 1}
FEATURE_SCHEMAS = {
    "v1": FEATURE_COLUMNS,
    "v2": FEATURE_COLUMNS_V2,
    "v2_task": FEATURE_COLUMNS_V2 + [TASK_COLUMN],
    "v1_task": FEATURE_COLUMNS + [TASK_COLUMN],
}

# Direction encodes a theoretical prior: +1 means "higher value -> more
# bot-like", -1 the reverse, 0 means unconstrained. Monotonic constraints
# reduce overfitting to spurious correlations and improve cross-dataset
# transfer by encoding literature-grounded priors directly into the model.
MONOTONE_DIRECTION = {
    "speed_cv": -1,                 # low variance -> more bot-like
    "normalized_jerk": -1,          # too-smooth -> more bot-like
    "turning_reversal_rate": -1,
    "micro_movement_fraction": 0,   # non-monotonic: both extremes are bot-like
    "dt_cv": -1,                    # too-regular timing -> more bot-like
    "straightness": +1,             # too-straight -> more bot-like
    "pause_fraction": -1,
    "submovements_per_s": -1,
}

EARLY_STOPPING_ROUNDS = 50

LIGHTGBM_DEFAULT_PARAMS = {
    "objective": "binary",
    # binary_logloss FIRST: early stopping uses only the first metric
    # (first_metric_only=True below). AUC saturates at 1.0 on small, easily
    # separable validation folds, which previously stopped training at
    # iteration 2 of 600; it is kept as a report-only metric.
    "metric": ["binary_logloss", "auc"],
    "learning_rate": 0.03,
    "num_leaves": 8,
    "min_data_in_leaf": 10,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def train_lightgbm(table: pd.DataFrame, feature_columns=FEATURE_COLUMNS,
                    monotone=None, num_boost_round: int = 400,
                    valid_table: pd.DataFrame | None = None,
                    sample_weight: np.ndarray | None = None,
                    valid_sample_weight: np.ndarray | None = None,
                    seed: int = 0,
                    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
                    categorical_columns=()):
    import lightgbm as lgb

    cols = list(feature_columns)
    if not cols:
        raise ValueError("At least one feature column is required")
    missing_train = set(cols + ["label"]) - set(table.columns)
    if missing_train:
        raise ValueError(f"Training table is missing columns {sorted(missing_train)}")
    if table.empty or table["label"].nunique() != 2:
        raise ValueError("Training table must contain both binary classes")
    if num_boost_round < 1:
        raise ValueError("num_boost_round must be positive")
    if valid_table is not None:
        missing_valid = set(cols + ["label"]) - set(valid_table.columns)
        if missing_valid:
            raise ValueError(f"Validation table is missing columns {sorted(missing_valid)}")
        if valid_table.empty or valid_table["label"].nunique() != 2:
            raise ValueError("Validation table must contain both binary classes")

    constraints = monotone or {}
    unknown_constraints = set(constraints) - set(cols)
    if unknown_constraints:
        raise ValueError(
            f"Monotone constraints reference unknown features {sorted(unknown_constraints)}"
        )
    monotone_constraints = [constraints.get(column, 0) for column in cols]
    if any(value not in (-1, 0, 1) for value in monotone_constraints):
        raise ValueError("Monotone constraint values must be -1, 0, or 1")

    train_set = lgb.Dataset(
        table[cols],
        label=table["label"],
        weight=sample_weight,
        feature_name=cols,
        categorical_feature=[c for c in cols if c in set(categorical_columns)] or "auto",
    )
    valid_sets, valid_names = [train_set], ["train"]
    if valid_table is not None:
        val_set = lgb.Dataset(
            valid_table[cols],
            label=valid_table["label"],
            weight=valid_sample_weight,
            reference=train_set,
            feature_name=cols,
        )
        valid_sets.append(val_set)
        valid_names.append("valid")

    params = {
        **LIGHTGBM_DEFAULT_PARAMS,
        "monotone_constraints": monotone_constraints,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "data_random_seed": seed,
    }
    model = lgb.train(
        params, train_set, num_boost_round=num_boost_round,
        valid_sets=valid_sets, valid_names=valid_names,
        callbacks=(
            [lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False)]
            if valid_table is not None else None
        ),
    )
    return model, cols


def predict(model, table: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    missing = set(feature_columns) - set(table.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns {sorted(missing)}")
    return model.predict(table[feature_columns])


if __name__ == "__main__":
    # Example usage -- replace with real session loading.
    #
    # sessions = {sid: pd.DataFrame({"x": ..., "y": ..., "t": ...}), ...}
    # labels = {sid: 0 or 1, ...}
    # table = build_feature_table(sessions, labels)
    # train_table = table[table["session_id"].isin(train_ids)]
    # val_table = table[table["session_id"].isin(val_ids)]
    # model, cols = train_lightgbm(train_table, valid_table=val_table)
    # probs = predict(model, val_table, cols)
    pass