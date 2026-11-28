"""
track_a_features.py

Builds the "Track A" (feature-engineered) input representation for the
Transformer classifier, on top of trajectory_features.py's session
parsing/cleaning. Adds what the DELBOT-Mouse-style analysis called out that
our original kinematic features (speed/direction/angular_change/curvature/
acceleration/jitter) don't cover on their own:

  - sin/cos encoding of direction and angular_change (raw radians have a fake
    discontinuity at +-pi that would otherwise confuse a model)
  - viewport-relative POSITION (x_norm, y_norm) -- corner-hugging / heatmap
    concentration is one of the strongest signals in that write-up, and it's
    invisible to any of our motion-derivative features, which are translation
    invariant by construction
  - per-step pause interval (log1p(dt)), exposed as its own input rather than
    buried as a denominator inside speed/acceleration
  - a ROLLING efficiency feature (displacement / path-length over a trailing
    window), turning the write-up's session-level "efficiency" metric into
    something computable at every timestep
  - session-level auxiliary scalars (full displacement, full efficiency,
    duration, point count) fused into the model separately from the sequence

All per-timestep features are aligned to the trajectory's INTERIOR points
(indices 1..n-2 of the raw session), since curvature/angular_change/
acceleration are only defined there; speed/direction/jitter/position are
trimmed to match so every feature in the output matrix shares one timestep
index.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features.trajectory_features import clean_session, normalize_coordinates, parse_session_file

FEATURE_NAMES = [
    "speed", "acceleration", "curvature", "jitter",
    "sin_direction", "cos_direction", "sin_angular_change", "cos_angular_change",
    "x_norm", "y_norm", "log1p_dt", "rolling_efficiency",
]
AUX_NAMES = ["log1p_displacement", "full_efficiency", "log1p_duration_s", "log1p_n_points"]


@dataclass
class SessionData:
    session_id: str
    features: np.ndarray   # (T, len(FEATURE_NAMES)), float32
    raw_xy: np.ndarray     # (T, 2), normalized interior coordinates
    dt_raw: np.ndarray     # (T,), float32 -- raw per-step seconds, for Time2Vec cumulative time
    aux: np.ndarray        # (len(AUX_NAMES),), float32
    label: int             # 0 = human, 1 = bot
    # Set for prefix examples: the original session they were cut from, and
    # the observed duration. Grouping (splits, SupCon positives, batch
    # balancing) must use parent_session_id, never the prefix session_id.
    parent_session_id: str | None = None
    prefix_seconds: float | None = None

    @property
    def group_id(self) -> str:
        return self.parent_session_id or self.session_id


def _rolling_efficiency(x: np.ndarray, y: np.ndarray, window: int = 50) -> np.ndarray:
    """
    efficiency_i = straight-line distance from point (i-window) to point i,
    divided by the actual path length walked over that span. 1.0 = perfectly
    direct motion, near 0 = lots of backtracking/looping. Uses an expanding
    window for the first `window` points (whatever history exists).
    """
    n = len(x)
    if n < 2:
        return np.zeros(n)
    dist = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    cum = np.concatenate([[0.0], np.cumsum(dist)])  # cum[i] = path length from point 0 to i
    idx = np.arange(n)
    a = np.maximum(idx - window, 0)
    path_len = cum[idx] - cum[a]
    disp = np.sqrt((x - x[a]) ** 2 + (y - y[a]) ** 2)
    eff = np.where(path_len > 1e-9, disp / np.maximum(path_len, 1e-9), 0.0)
    return np.clip(eff, 0.0, 1.0)


def build_track_a_features(
    session: dict,
    label: int,
    normalize: str = "viewport",
    screen_width: float | None = None,
    screen_height: float | None = None,
    efficiency_window: int = 50,
) -> SessionData | None:
    """
    session: output of clean_session(parse_session_file(...)) or parse_session_dict(...)
    label: 0 for human, 1 for bot

    normalize defaults to "viewport" here (not "session" as in trajectory_features'
    default) because position is now a MODEL INPUT, not just a stat we compare --
    per-session bounding-box normalization would erase "how much of the screen
    the trajectory used", which is exactly the corner-hugging signal we want the
    position channels to carry. Pass real screen_width/screen_height if your
    dataset has them; falls back to "session" normalization with a warning if not
    (some signal lost, but still runnable).
    """
    x, y, t = session["x"], session["y"], session["t"]
    sid = session["session_id"]
    n = len(x)
    if n < 3:
        return None

    if normalize == "viewport" and (not screen_width or not screen_height):
        normalize = "session"  # fallback; caller should pass real dims when available
    x_n, y_n = normalize_coordinates(x, y, mode=normalize, screen_width=screen_width, screen_height=screen_height)

    dt = np.diff(t) / 1000.0
    dx, dy = np.diff(x_n), np.diff(y_n)
    dist = np.sqrt(dx**2 + dy**2)
    speed = dist / np.maximum(dt, 1e-9)
    direction = np.arctan2(dy, dx)

    raw_dtheta = np.diff(direction)
    angular_change = np.arctan2(np.sin(raw_dtheta), np.cos(raw_dtheta))

    xp = (x_n[2:] - x_n[:-2]) / 2.0
    yp = (y_n[2:] - y_n[:-2]) / 2.0
    xpp = x_n[2:] - 2 * x_n[1:-1] + x_n[:-2]
    ypp = y_n[2:] - 2 * y_n[1:-1] + y_n[:-2]
    denom = (xp**2 + yp**2) ** 1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = np.abs(xp * ypp - yp * xpp) / denom
    curvature = np.where(denom < 1e-9, 0.0, curvature)

    accel_dt = dt[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        acceleration = (speed[1:] - speed[:-1]) / np.maximum(accel_dt, 1e-9)

    smooth_window = min(5, len(x_n))
    kernel = np.ones(smooth_window) / smooth_window
    x_smooth = np.convolve(x_n, kernel, mode="same")
    y_smooth = np.convolve(y_n, kernel, mode="same")
    x_smooth[:2], x_smooth[-2:] = x_n[:2], x_n[-2:]
    y_smooth[:2], y_smooth[-2:] = y_n[:2], y_n[-2:]
    jitter = np.sqrt((x_n - x_smooth) ** 2 + (y_n - y_smooth) ** 2)

    efficiency = _rolling_efficiency(x_n, y_n, window=efficiency_window)

    # align everything to interior points i = 1..n-2 (length n-2), matching
    # curvature/angular_change/acceleration which are only defined there
    speed_a = speed[1:]
    direction_a = direction[1:]
    dt_a = dt[1:]
    jitter_a = jitter[1:-1]
    x_a, y_a = x_n[1:-1], y_n[1:-1]
    eff_a = efficiency[1:-1]

    lengths = {len(speed_a), len(direction_a), len(angular_change), len(curvature),
               len(acceleration), len(jitter_a), len(x_a), len(y_a), len(dt_a), len(eff_a)}
    if len(lengths) != 1:
        raise AssertionError(f"feature length mismatch in session {sid}: {lengths}")

    features = np.stack([
        speed_a, acceleration, curvature, jitter_a,
        np.sin(direction_a), np.cos(direction_a),
        np.sin(angular_change), np.cos(angular_change),
        x_a, y_a, np.log1p(dt_a), eff_a,
    ], axis=1).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    full_disp = float(np.sqrt((x_n[-1] - x_n[0]) ** 2 + (y_n[-1] - y_n[0]) ** 2))
    full_path = float(np.sum(dist))
    full_eff = full_disp / full_path if full_path > 1e-9 else 0.0
    duration_s = float((t[-1] - t[0]) / 1000.0)
    aux = np.array([
        np.log1p(full_disp), full_eff, np.log1p(max(duration_s, 0.0)), np.log1p(n),
    ], dtype=np.float32)

    raw_xy = np.stack([x_a, y_a], axis=1).astype(np.float32)
    return SessionData(
        session_id=sid,
        features=features,
        raw_xy=raw_xy,
        dt_raw=dt_a.astype(np.float32),
        aux=aux,
        label=label,
    )


def build_prefix_session(
    session: dict,
    label: int,
    prefix_seconds: float,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
) -> SessionData | None:
    """Build MIM-Net inputs from ONLY the first `prefix_seconds` of a session.

    The session is truncated by elapsed time BEFORE coordinate normalization
    and feature calculation, so per-step features, prefix-local coordinate
    bounds (normalize="session") and aux scalars never see later events.
    Training and every evaluator must use this one function.

    session: dict with "session_id", "x", "y", and "t" in milliseconds.
    Returns None when the session is shorter than the prefix or the prefix has
    too few events for interior-point features.
    """
    if not np.isfinite(prefix_seconds) or prefix_seconds <= 0:
        raise ValueError("prefix_seconds must be a finite positive duration")
    t = np.asarray(session["t"], dtype=np.float64)
    if len(t) == 0 or (t[-1] - t[0]) / 1000.0 < prefix_seconds:
        return None
    end = int(np.searchsorted(t, t[0] + prefix_seconds * 1000.0, side="right"))
    parent = str(session["session_id"])
    prefix = {
        "session_id": f"{parent}@{prefix_seconds:g}s",
        "x": np.asarray(session["x"])[:end],
        "y": np.asarray(session["y"])[:end],
        "t": t[:end],
    }
    data = build_track_a_features(
        prefix, label=label, normalize=normalize,
        screen_width=screen_width, screen_height=screen_height,
    )
    if data is None:
        return None
    data.parent_session_id = parent
    data.prefix_seconds = float(prefix_seconds)
    return data


def load_labeled_sessions(
    human_dir: str | Path, bot_dir: str | Path, min_dt_ms: float = 1.0,
    normalize: str = "viewport", screen_width: float | None = None, screen_height: float | None = None,
) -> list[SessionData]:
    """Load every .json session file from human_dir (label=0) and bot_dir (label=1)."""
    out: list[SessionData] = []
    for label, d in ((0, human_dir), (1, bot_dir)):
        d = Path(d)
        for p in sorted(d.glob("*.json")):
            try:
                session = clean_session(parse_session_file(p), min_dt_ms=min_dt_ms)
                sd = build_track_a_features(
                    session, label=label, normalize=normalize,
                    screen_width=screen_width, screen_height=screen_height,
                )
                if sd is not None:
                    out.append(sd)
            except Exception as e:
                print(f"  [skip] {p}: {e}")
    return out
