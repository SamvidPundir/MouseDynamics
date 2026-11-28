from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


FEATURE_NAMES = (
    "log1p_dt_s",
    "asinh_dx_scale",
    "asinh_dy_scale",
    "log1p_speed_scale",
    "signed_log1p_acceleration_scale",
    "sin_turn",
    "cos_turn",
    "clipped_curvature_scale",
    "pause_over_80ms",
)
EVENT_FEATURE_DIM = len(FEATURE_NAMES)
TARGET_DIM = 3


class EventObservation(NamedTuple):
    features: np.ndarray
    elapsed_seconds: float
    incoming_target: np.ndarray | None


@dataclass(frozen=True)
class CausalTrajectory:
    session_id: str
    features: np.ndarray
    incoming_targets: np.ndarray
    target_mask: np.ndarray
    elapsed_seconds: np.ndarray

    def __post_init__(self) -> None:
        count = self.features.shape[0]
        if self.features.shape != (count, EVENT_FEATURE_DIM):
            raise ValueError(f"Expected event features with width {EVENT_FEATURE_DIM}")
        if self.incoming_targets.shape != (count, TARGET_DIM):
            raise ValueError(f"Expected incoming targets with width {TARGET_DIM}")
        if self.target_mask.shape != (count,) or self.elapsed_seconds.shape != (count,):
            raise ValueError("Trajectory masks and elapsed time must align with events")
        if count == 0:
            raise ValueError("A trajectory must contain at least one event")
        if not np.isfinite(self.features).all() or not np.isfinite(self.incoming_targets).all():
            raise ValueError("Trajectory features and targets must be finite")
        if not np.isfinite(self.elapsed_seconds).all():
            raise ValueError("Elapsed time must be finite")


class CausalFeatureStream:
    """Incrementally derive event features without reading future events."""

    def __init__(self, coordinate_scale_px: float = 20.0):
        if not np.isfinite(coordinate_scale_px) or coordinate_scale_px <= 0:
            raise ValueError("coordinate_scale_px must be finite and positive")
        self.coordinate_scale_px = float(coordinate_scale_px)
        self._previous: tuple[float, float, float] | None = None
        self._previous_previous: tuple[float, float, float] | None = None
        self._previous_heading: float | None = None
        self._previous_speed: float | None = None
        self._elapsed_origin_ms: float | None = None

    def update(self, x: float, y: float, timestamp_ms: float) -> EventObservation:
        values = np.asarray([x, y, timestamp_ms], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Mouse event coordinates and timestamp must be finite")
        x, y, timestamp_ms = map(float, values)

        if self._previous is None:
            self._elapsed_origin_ms = timestamp_ms
            self._previous = (x, y, timestamp_ms)
            return EventObservation(
                np.zeros(EVENT_FEATURE_DIM, dtype=np.float32),
                0.0,
                None,
            )

        previous_x, previous_y, previous_t = self._previous
        dt_s = (timestamp_ms - previous_t) / 1000.0
        if dt_s <= 0.0:
            raise ValueError("Mouse event timestamps must be strictly increasing")

        dx = x - previous_x
        dy = y - previous_y
        distance = float(np.hypot(dx, dy))
        speed = distance / dt_s
        acceleration = (
            0.0
            if self._previous_speed is None
            else (speed - self._previous_speed) / max(dt_s, 1e-6)
        )
        heading = (
            self._previous_heading
            if distance <= 1e-9
            else float(np.arctan2(dy, dx))
        )
        turn = (
            0.0
            if self._previous_heading is None
            else float(np.arctan2(
                np.sin(heading - self._previous_heading),
                np.cos(heading - self._previous_heading),
            ))
        )

        curvature = 0.0
        if self._previous_previous is not None:
            old_x, old_y, _ = self._previous_previous
            side_a = float(np.hypot(previous_x - old_x, previous_y - old_y))
            side_b = distance
            side_c = float(np.hypot(x - old_x, y - old_y))
            denominator = side_a * side_b * side_c
            if denominator > 1e-9:
                cross = abs(
                    (previous_x - old_x) * (y - old_y)
                    - (previous_y - old_y) * (x - old_x)
                )
                curvature = min(10.0, 2.0 * cross / denominator)

        scale = self.coordinate_scale_px
        features = np.asarray(
            [
                np.log1p(dt_s),
                np.arcsinh(dx / scale),
                np.arcsinh(dy / scale),
                np.log1p(speed / scale),
                np.sign(acceleration) * np.log1p(abs(acceleration) / scale),
                np.sin(turn),
                np.cos(turn),
                np.clip(curvature * scale, 0.0, 10.0),
                float(dt_s > 0.080),
            ],
            dtype=np.float32,
        )

        reference_heading = self._previous_heading or 0.0
        cos_heading = np.cos(reference_heading)
        sin_heading = np.sin(reference_heading)
        target_dx = (cos_heading * dx + sin_heading * dy) / scale
        target_dy = (-sin_heading * dx + cos_heading * dy) / scale
        incoming_target = np.asarray(
            [target_dx, target_dy, np.log(dt_s)],
            dtype=np.float32,
        )

        self._previous_previous = self._previous
        self._previous = (x, y, timestamp_ms)
        if heading is not None:
            self._previous_heading = heading
        self._previous_speed = speed
        elapsed = (timestamp_ms - float(self._elapsed_origin_ms)) / 1000.0
        return EventObservation(features, elapsed, incoming_target)


def build_causal_trajectory(
    session_id: str,
    x: np.ndarray,
    y: np.ndarray,
    timestamps_ms: np.ndarray,
    coordinate_scale_px: float = 20.0,
) -> CausalTrajectory:
    if not np.isfinite(coordinate_scale_px) or coordinate_scale_px <= 0:
        raise ValueError("coordinate_scale_px must be finite and positive")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    timestamps_ms = np.asarray(timestamps_ms, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or timestamps_ms.ndim != 1:
        raise ValueError("x, y, and timestamps_ms must be one-dimensional")
    if not (len(x) == len(y) == len(timestamps_ms)):
        raise ValueError("x, y, and timestamps_ms must have identical lengths")
    if len(x) == 0:
        raise ValueError("A trajectory must contain at least one event")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(timestamps_ms).all():
        raise ValueError("Mouse trajectory values must be finite")
    delta_time = np.diff(timestamps_ms) / 1000.0
    if np.any(delta_time <= 0):
        raise ValueError("Mouse event timestamps must be strictly increasing")

    count = len(x)
    scale = float(coordinate_scale_px)
    dx = np.diff(x)
    dy = np.diff(y)
    distance = np.hypot(dx, dy)
    speed = distance / delta_time
    move_headings = np.arctan2(dy, dx)
    moving = distance > 1e-9
    latest_moving_index = np.maximum.accumulate(
        np.where(moving, np.arange(len(moving)), -1)
    )
    headings = np.zeros(count, dtype=np.float64)
    has_heading = latest_moving_index >= 0
    headings[1:][has_heading] = move_headings[latest_moving_index[has_heading]]

    features = np.zeros((count, EVENT_FEATURE_DIM), dtype=np.float32)
    features[1:, 0] = np.log1p(delta_time)
    features[1:, 1] = np.arcsinh(dx / scale)
    features[1:, 2] = np.arcsinh(dy / scale)
    features[1:, 3] = np.log1p(speed / scale)
    features[1:, 6] = 1.0
    features[1:, 8] = (delta_time > 0.080).astype(np.float32)

    if count > 2:
        acceleration = (speed[1:] - speed[:-1]) / np.maximum(delta_time[1:], 1e-6)
        features[2:, 4] = np.sign(acceleration) * np.log1p(np.abs(acceleration) / scale)
        turn = np.arctan2(
            np.sin(headings[2:] - headings[1:-1]),
            np.cos(headings[2:] - headings[1:-1]),
        )
        features[2:, 5] = np.sin(turn)
        features[2:, 6] = np.cos(turn)
        side_a = np.hypot(np.diff(x[:-1]), np.diff(y[:-1]))
        side_b = distance[1:]
        side_c = np.hypot(x[2:] - x[:-2], y[2:] - y[:-2])
        cross = np.abs(
            (x[1:-1] - x[:-2]) * (y[2:] - y[:-2])
            - (y[1:-1] - y[:-2]) * (x[2:] - x[:-2])
        )
        denominator = side_a * side_b * side_c
        curvature = np.divide(
            2.0 * cross,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 1e-9,
        )
        features[2:, 7] = np.clip(curvature * scale, 0.0, 10.0)

    targets = np.zeros((count, TARGET_DIM), dtype=np.float32)
    target_mask = np.zeros(count, dtype=bool)
    if count > 1:
        reference_heading = headings[:-1]
        cos_heading = np.cos(reference_heading)
        sin_heading = np.sin(reference_heading)
        targets[1:, 0] = (cos_heading * dx + sin_heading * dy) / scale
        targets[1:, 1] = (-sin_heading * dx + cos_heading * dy) / scale
        targets[1:, 2] = np.log(delta_time)
        target_mask[1:] = True
    elapsed = ((timestamps_ms - timestamps_ms[0]) / 1000.0).astype(np.float32)
    return CausalTrajectory(
        session_id=session_id,
        features=features,
        incoming_targets=targets,
        target_mask=target_mask,
        elapsed_seconds=elapsed,
    )
