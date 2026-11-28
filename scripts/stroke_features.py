"""Causal neuromotor stroke features (simplified sigma-lognormal view).

Human aimed movements are composed of sub-movements whose speed profiles are
approximately lognormal in time (Plamondon's kinematic theory; used for bot
detection in BeCAPTCHA-Mouse, Acien et al. 2022). This module segments a
trajectory into strokes at pauses and speed minima, fits each completed stroke
with a lognormal speed profile by weighted moments of log-time, and exposes
per-event features that only use strokes completed *before* that event, plus
the progress of the current stroke.

The moment fit is an approximation of full sigma-lognormal parameter
extraction (no iterative refinement, one lognormal per stroke); the fit error
is itself a feature, so poorly-lognormal strokes are visible to the model.
"""

from __future__ import annotations

import numpy as np

STROKE_FEATURE_NAMES = (
    "has_completed_stroke",
    "last_log_duration_s",
    "last_log_path_scale",
    "last_log_peak_speed_scale",
    "last_time_to_peak_ratio",
    "last_lognormal_sigma",
    "last_lognormal_fit_error",
    "last_straightness",
    "last_speed_peaks",
    "current_log_elapsed_s",
    "current_log_path_scale",
    "current_speed_over_peak",
)
STROKE_FEATURE_DIM = len(STROKE_FEATURE_NAMES)

PAUSE_S = 0.080          # gap that always ends a stroke
MINIMUM_RATIO = 0.25     # speed minimum below this fraction of the stroke peak ends a stroke
MIN_STROKE_EVENTS = 4


def reconstruct_xy_t(features: np.ndarray, elapsed_seconds: np.ndarray,
                     coordinate_scale_px: float = 20.0):
    """Invert MoPE's causal event features back to relative x, y (px) and t (s).

    features[:, 1:3] = asinh(d/scale); the first event has zero displacement.
    """
    dx = np.sinh(features[:, 1].astype(np.float64)) * coordinate_scale_px
    dy = np.sinh(features[:, 2].astype(np.float64)) * coordinate_scale_px
    dx[0] = dy[0] = 0.0
    return np.cumsum(dx), np.cumsum(dy), np.asarray(elapsed_seconds, dtype=np.float64)


def lognormal_moment_fit(tau: np.ndarray, speed: np.ndarray) -> tuple[float, float, float]:
    """Fit v(tau) ~ D * LogNormal(tau; mu, sigma) by speed-weighted log-time moments.

    Returns (mu, sigma, normalized RMSE of the fitted profile vs the observed one).
    """
    weights = np.clip(speed, 0.0, None)
    total = weights.sum()
    if total <= 0 or len(tau) < 3:
        return 0.0, 0.0, 1.0
    weights = weights / total
    log_tau = np.log(tau)
    mu = float(np.sum(weights * log_tau))
    sigma = float(np.sqrt(max(np.sum(weights * (log_tau - mu) ** 2), 1e-6)))
    dt = np.gradient(tau) if len(tau) > 1 else np.ones_like(tau)
    distance = float(np.sum(speed * dt))
    fitted = distance / (sigma * np.sqrt(2.0 * np.pi) * tau) * np.exp(
        -((log_tau - mu) ** 2) / (2.0 * sigma ** 2))
    peak = max(float(speed.max()), 1e-9)
    error = float(np.sqrt(np.mean((speed - fitted) ** 2)) / peak)
    return mu, sigma, min(error, 5.0)


def segment_strokes(t: np.ndarray, speed: np.ndarray, dt: np.ndarray) -> list[tuple[int, int]]:
    """Stroke [start, end) event ranges over the per-step arrays (index i = step into event i+1).

    A stroke ends at a pause, a stationary step, or a speed minimum below
    MINIMUM_RATIO of the stroke's running peak (a sub-movement boundary).
    Each boundary is decided using at most one later step.
    """
    strokes = []
    start, peak = 0, 0.0
    n = len(speed)
    for i in range(n):
        if dt[i] > PAUSE_S or speed[i] <= 1e-9:
            if i - start >= MIN_STROKE_EVENTS:
                strokes.append((start, i))
            start, peak = i + 1, 0.0
            continue
        peak = max(peak, speed[i])
        is_minimum = (0 < i < n - 1 and i > start and speed[i] <= speed[i - 1]
                      and speed[i] < speed[i + 1] and speed[i] < MINIMUM_RATIO * peak)
        if is_minimum:
            if i + 1 - start >= MIN_STROKE_EVENTS:
                strokes.append((start, i + 1))
            start, peak = i, speed[i]
    return strokes


def stroke_summary(x, y, t, speed, start: int, end: int, scale: float) -> np.ndarray:
    """Features of a completed stroke over steps [start, end)."""
    step_t = t[start + 1:end + 1]
    v = speed[start:end]
    tau = step_t - t[start] + 1e-3
    duration = float(step_t[-1] - t[start])
    px, py = x[start:end + 1], y[start:end + 1]
    path = float(np.sum(np.hypot(np.diff(px), np.diff(py))))
    chord = float(np.hypot(px[-1] - px[0], py[-1] - py[0]))
    peak_index = int(np.argmax(v))
    _, sigma, error = lognormal_moment_fit(tau, v)
    interior = v[1:-1]
    peaks = int(np.sum((interior > v[:-2]) & (interior >= v[2:]))) if len(v) > 2 else 0
    return np.asarray([
        1.0,
        np.log1p(duration),
        np.log1p(path / scale),
        np.log1p(float(v.max()) / scale),
        float(tau[peak_index] / max(tau[-1], 1e-6)),
        min(sigma, 3.0),
        error,
        chord / path if path > 1e-9 else 1.0,
        min(peaks, 10) / 10.0,
    ], dtype=np.float32)


def causal_stroke_features(features: np.ndarray, elapsed_seconds: np.ndarray,
                           coordinate_scale_px: float = 20.0) -> np.ndarray:
    """(N, STROKE_FEATURE_DIM) features; row j only uses events <= j (plus the
    stroke-boundary rule's one-step lookahead, so completed strokes are only
    exposed from two events after they end)."""
    x, y, t = reconstruct_xy_t(features, elapsed_seconds, coordinate_scale_px)
    count = len(t)
    out = np.zeros((count, STROKE_FEATURE_DIM), dtype=np.float32)
    if count < 3:
        return out
    dt = np.maximum(np.diff(t), 1e-4)
    speed = np.hypot(np.diff(x), np.diff(y)) / dt
    strokes = segment_strokes(t, speed, dt)

    # Completed-stroke features become visible two events after the stroke end.
    last = np.zeros(9, dtype=np.float32)
    stroke_iter = iter(strokes)
    pending = next(stroke_iter, None)
    current_start, current_peak = 0, 0.0
    for j in range(1, count):
        step = j - 1
        while pending is not None and pending[1] + 1 <= step:
            last = stroke_summary(x, y, t, speed, pending[0], pending[1], coordinate_scale_px)
            pending = next(stroke_iter, None)
        if dt[step] > PAUSE_S or speed[step] <= 1e-9:
            current_start, current_peak = step + 1, 0.0
        current_peak = max(current_peak, speed[step])
        if step >= current_start:
            elapsed = t[j] - t[current_start]
            path = float(np.sum(np.hypot(np.diff(x[current_start:j + 1]),
                                         np.diff(y[current_start:j + 1]))))
            ratio = speed[step] / current_peak if current_peak > 0 else 0.0
        else:
            elapsed, path, ratio = 0.0, 0.0, 0.0
        if current_peak > 0 and ratio < MINIMUM_RATIO and step > current_start:
            current_start, current_peak = step, speed[step]
        out[j, :9] = last
        out[j, 9] = np.log1p(max(elapsed, 0.0))
        out[j, 10] = np.log1p(path / coordinate_scale_px)
        out[j, 11] = ratio
    return out
