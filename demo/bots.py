"""Synthetic cursor bots used by the demo (mirrored in demo/static/bots.js).

All produce (x_px, y_px, t_ms) events visiting random targets on a page.
- linear:        straight lines at constant speed, fixed 16 ms tick (scripted/Selenium-like)
- bezier:        curved paths with ease-in-out speed, fixed 16 ms tick (pyHM-like)
- human_timing:  the bezier path with human-like jittered event intervals (evasion attempt)
"""

from __future__ import annotations

import numpy as np

BOT_TYPES = ("linear", "bezier", "human_timing")
TICK_MS = 16.0


def _targets(rng, n, width, height):
    return np.column_stack([rng.uniform(40, width - 40, n), rng.uniform(60, height - 40, n)])


def _human_dt(rng, n):
    # Browser-like human cadence: mostly 8-25 ms, with occasional short pauses.
    dt = rng.lognormal(mean=np.log(16.5), sigma=0.25, size=n)
    pauses = rng.random(n) < 0.02
    dt[pauses] += rng.uniform(60, 300, pauses.sum())
    return np.clip(dt, 4.0, None)


def _ease(u):
    return u * u * (3 - 2 * u)  # smoothstep (minimum-jerk-like speed profile)


def generate(bot_type: str, seconds: float = 30.0, width: float = 1500.0,
             height: float = 750.0, seed: int = 0) -> np.ndarray:
    if bot_type not in BOT_TYPES:
        raise ValueError(f"Unknown bot type {bot_type!r}")
    rng = np.random.default_rng(seed)
    position = np.array([width / 2, height / 2])
    points = [position]
    while True:
        target = _targets(rng, 1, width, height)[0]
        distance = np.linalg.norm(target - position)
        if bot_type == "linear":
            steps = max(2, int(distance / rng.uniform(12, 20)))  # constant speed
            u = np.linspace(0, 1, steps + 1)[1:]
            path = position + np.outer(u, target - position)
        else:
            normal = np.array([-(target - position)[1], (target - position)[0]]) / max(distance, 1)
            c1 = position + (target - position) * 0.3 + normal * rng.normal(0, 0.25) * distance
            c2 = position + (target - position) * 0.7 + normal * rng.normal(0, 0.25) * distance
            steps = max(4, int(distance / rng.uniform(8, 14)))
            u = _ease(np.linspace(0, 1, steps + 1)[1:])[:, None]
            path = ((1 - u) ** 3 * position + 3 * (1 - u) ** 2 * u * c1
                    + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * target)
        points.extend(np.round(path))  # browsers report integer pixels
        # Dwell at the target (a "click"), emitting no movement.
        points.append(None)
        position = target
        if len([p for p in points if p is not None]) * TICK_MS > seconds * 1000 * 1.2:
            break
    xs, ts, t = [], [], 0.0
    n = len(points)
    dts = _human_dt(rng, n) if bot_type == "human_timing" else np.full(n, TICK_MS)
    for point, dt in zip(points, dts):
        if point is None:
            t += rng.uniform(150, 400)  # dwell / click
            continue
        t += dt
        xs.append(point)
        ts.append(t)
        if t > seconds * 1000:
            break
    xy = np.array(xs, dtype=np.float64)
    return np.column_stack([xy, np.array(ts)])
