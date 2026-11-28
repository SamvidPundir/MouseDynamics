"""
trajectory_features.py

Parses raw mouse-trajectory session JSON (the (x, y, t) format used in
mouse_movements.json) and derives behavioral features used to compare
human vs bot movement:

    speed, direction, angular change, curvature, acceleration, jitter

Each feature is computed WITHIN a single session/trajectory (never mixed
across sessions), since mixing sessions of different length/sampling rate
distorts distribution comparisons.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------

# Matches "[123,456]" pairs, used by mousemove_total_behaviour
_PAIR_RE = re.compile(r"\[(-?\d+),(-?\d+)\]")
# Matches "m(123,456)" tokens, used by total_behaviour (mixed event stream)
_MOVE_RE = re.compile(r"m\((-?\d+),(-?\d+)\)")


def parse_session_file(path: str | Path) -> dict:
    """Load one session JSON file and return raw x, y, t arrays (unfiltered)."""
    with open(path, "r") as f:
        data = json.load(f)
    return parse_session_dict(data)


def parse_session_dict(data: dict) -> dict:
    """
    Parse a single session dict with keys:
        session_id, mousemove_times, mousemove_total_behaviour
    (total_behaviour is also available but mousemove_total_behaviour /
    mousemove_times already isolate pure mouse-move events, which is what
    we want for trajectory kinematics.)

    Returns dict: {session_id, x (np.ndarray), y (np.ndarray), t (np.ndarray ms)}
    """
    session_id = data.get("session_id", "unknown")

    times_raw = data.get("mousemove_times", "")
    # trailing commas produce an empty last token -> filter them out
    t = np.array([int(v) for v in times_raw.split(",") if v.strip() != ""], dtype=np.float64)

    pts_raw = data.get("mousemove_total_behaviour", "")
    pts = _PAIR_RE.findall(pts_raw)
    if not pts:
        # fall back to the mixed event stream if mousemove_total_behaviour is absent
        pts = _MOVE_RE.findall(data.get("total_behaviour", ""))

    xy = np.array(pts, dtype=np.float64)
    if xy.size == 0:
        x = np.array([])
        y = np.array([])
    else:
        x, y = xy[:, 0], xy[:, 1]

    # align lengths defensively (times / points can be off by one due to
    # trailing delimiters in the raw export)
    n = min(len(x), len(t))
    x, y, t = x[:n], y[:n], t[:n]

    return {"session_id": session_id, "x": x, "y": y, "t": t}


def normalize_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    mode: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalize coordinates to roughly [0, 1] before feature extraction, so
    sessions recorded on different screen sizes / trajectory extents are
    comparable.

    mode="session" (default): ISOTROPIC per-session bounding-box normalization.
        Both x and y are divided by the SAME scale factor (the larger of the
        session's own width/height span), then shifted to start at 0. This
        keeps angles undistorted -- important because direction, angular_change
        and curvature are all angle/geometry-based features. A non-isotropic
        (independent x and y) min-max would stretch whichever axis has the
        smaller range, silently changing every angle in the trajectory.
        Caveat: this uses each session's own bounding box, so it normalizes
        away *how much of the screen* the trajectory covered. A human who
        barely moves in a corner and a human who sweeps the whole screen will
        both get rescaled to fill [0,1]-ish. If "how much of the screen was
        used" is itself a signal you care about, use mode="viewport" instead.

    mode="viewport": divide x by screen_width and y by screen_height
        independently. This is the standard choice when you actually know
        the real screen/viewport size (not derivable from this sample file --
        it has no screen_width/height field, so pass it explicitly, e.g. from
        a companion field in your real dataset). Note this is NOT isotropic
        unless screen_width == screen_height, so it will also mildly affect
        angle-based features, but it correctly reflects each user's own
        screen geometry rather than an arbitrary trajectory bounding box.

    Returns (x_norm, y_norm), each roughly in [0, 1] (mode="session" can
    slightly exceed the shorter axis's [0,1] range by construction; mode=
    "viewport" can exceed [0,1] if the trajectory goes outside the given
    screen dimensions).
    """
    if len(x) == 0:
        return x, y

    if mode == "viewport":
        if not screen_width or not screen_height:
            raise ValueError("mode='viewport' requires screen_width and screen_height")
        return x / screen_width, y / screen_height

    if mode == "session":
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        span = max(x_max - x_min, y_max - y_min)
        if span < 1e-9:
            return np.zeros_like(x), np.zeros_like(y)
        x_norm = (x - x_min) / span
        y_norm = (y - y_min) / span
        return x_norm, y_norm

    if mode == "none":
        return x, y

    raise ValueError(f"unknown normalization mode: {mode}")


def clean_session(session: dict, min_dt_ms: float = 1.0) -> dict:
    """
    Drop points with non-positive or non-increasing dt (duplicate timestamps,
    out-of-order events) which would otherwise blow up speed/accel via
    division by ~0. Keeps the first point of any zero-dt run.
    """
    x, y, t = session["x"], session["y"], session["t"]
    if len(t) < 2:
        return {**session, "x": x, "y": y, "t": t}

    keep = [0]
    for i in range(1, len(t)):
        if t[i] - t[keep[-1]] >= min_dt_ms:
            keep.append(i)
    keep = np.array(keep)
    return {**session, "x": x[keep], "y": y[keep], "t": t[keep]}


# ----------------------------------------------------------------------
# Feature computation (all operate on ONE trajectory at a time)
# ----------------------------------------------------------------------

@dataclass
class TrajectoryFeatures:
    session_id: str
    n_points: int
    speed: np.ndarray = field(repr=False)          # px / s,           len n-1
    direction: np.ndarray = field(repr=False)       # radians,          len n-1
    angular_change: np.ndarray = field(repr=False)  # radians,          len n-2
    curvature: np.ndarray = field(repr=False)       # 1/px,             len n-2
    acceleration: np.ndarray = field(repr=False)    # px / s^2,         len n-2
    jitter: np.ndarray = field(repr=False)          # px,               len n


def compute_features(
    session: dict,
    jitter_smooth_window: int = 5,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
) -> TrajectoryFeatures:
    """
    Compute the 5 kinematic features for a single (already-cleaned) trajectory.

    Coordinates are normalized first (see normalize_coordinates) so that
    speed/curvature/jitter are comparable across sessions of different
    screen sizes or trajectory extents, rather than depending on raw pixel
    scale. Pass normalize="none" to skip this and work in raw pixels.

    speed_t            = d_t / dt_t
    direction_t        = atan2(dy_t, dx_t)
    angular_change_t   = wrap(direction_t - direction_{t-1})
    curvature_t        = |x'y'' - y'x''| / (x'^2 + y'^2)^1.5   (central differences)
    acceleration_t     = (speed_t - speed_{t-1}) / dt_t
    jitter_t           = || (x_t, y_t) - smoothed(x_t, y_t) ||
    """
    x, y, t = session["x"], session["y"], session["t"]
    sid = session["session_id"]
    n = len(x)
    if n < 4:
        empty = np.array([])
        return TrajectoryFeatures(sid, n, empty, empty, empty, empty, empty, empty)

    if normalize != "none":
        x, y = normalize_coordinates(x, y, mode=normalize, screen_width=screen_width, screen_height=screen_height)

    dt = np.diff(t) / 1000.0  # seconds
    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)

    speed = dist / dt  # length n-1

    direction = np.arctan2(dy, dx)  # length n-1

    raw_dtheta = np.diff(direction)  # length n-2
    angular_change = np.arctan2(np.sin(raw_dtheta), np.cos(raw_dtheta))  # wrap to [-pi, pi]

    # curvature via central differences on interior points
    xp = (x[2:] - x[:-2]) / 2.0
    yp = (y[2:] - y[:-2]) / 2.0
    xpp = x[2:] - 2 * x[1:-1] + x[:-2]
    ypp = y[2:] - 2 * y[1:-1] + y[:-2]
    denom = (xp**2 + yp**2) ** 1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = np.abs(xp * ypp - yp * xpp) / denom
    curvature = np.where(denom < 1e-9, 0.0, curvature)  # length n-2

    accel_dt = dt[1:]  # align with speed[1:] - speed[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        acceleration = (speed[1:] - speed[:-1]) / accel_dt
    acceleration = np.where(accel_dt < 1e-9, 0.0, acceleration)  # length n-2

    # jitter = deviation from a moving-average smoothed path
    jitter = _compute_jitter(x, y, window=jitter_smooth_window)  # length n

    return TrajectoryFeatures(
        session_id=sid,
        n_points=n,
        speed=_finite(speed),
        direction=_finite(direction),
        angular_change=_finite(angular_change),
        curvature=_finite(curvature),
        acceleration=_finite(acceleration),
        jitter=_finite(jitter),
    )


def _compute_jitter(x: np.ndarray, y: np.ndarray, window: int = 5) -> np.ndarray:
    """High-frequency deviation from a centered moving-average smoothed path."""
    if len(x) < window:
        return np.zeros_like(x)
    kernel = np.ones(window) / window
    x_smooth = np.convolve(x, kernel, mode="same")
    y_smooth = np.convolve(y, kernel, mode="same")
    # fix edge effects from 'same'-mode convolution by clamping to raw values
    half = window // 2
    x_smooth[:half] = x[:half]
    x_smooth[-half:] = x[-half:]
    y_smooth[:half] = y[:half]
    y_smooth[-half:] = y[-half:]
    return np.sqrt((x - x_smooth) ** 2 + (y - y_smooth) ** 2)


def _finite(arr: np.ndarray) -> np.ndarray:
    return arr[np.isfinite(arr)]


# ----------------------------------------------------------------------
# Convenience: file/dir -> features
# ----------------------------------------------------------------------

def features_from_file(
    path: str | Path,
    min_dt_ms: float = 1.0,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
) -> TrajectoryFeatures:
    session = clean_session(parse_session_file(path), min_dt_ms=min_dt_ms)
    return compute_features(session, normalize=normalize, screen_width=screen_width, screen_height=screen_height)


def features_from_dir(
    dir_path: str | Path,
    min_dt_ms: float = 1.0,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
) -> list[TrajectoryFeatures]:
    """Compute features for every .json session file in a directory (one trajectory each)."""
    dir_path = Path(dir_path)
    results = []
    for p in sorted(dir_path.glob("*.json")):
        try:
            results.append(features_from_file(
                p, min_dt_ms=min_dt_ms, normalize=normalize,
                screen_width=screen_width, screen_height=screen_height,
            ))
        except Exception as e:
            print(f"  [skip] {p.name}: {e}")
    return results
