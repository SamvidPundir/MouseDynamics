
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from preprocessing.track_a_features import (
    SessionData,
    build_track_a_features,
)
from features.trajectory_features import clean_session


def split_shen_sessions_by_user(
    sessions: list[SessionData],
    test_fraction: float,
    seed: int,
) -> tuple[list[SessionData], list[SessionData]]:
    """Reserve whole ShenStatic user groups for a one-class human holdout."""
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("Shen test fraction must be in [0, 1)")
    if test_fraction == 0:
        return sessions, []

    grouped: dict[str, list[SessionData]] = {}
    for session in sessions:
        parts = session.session_id.split("/")
        if len(parts) < 3 or parts[0] != "shen":
            raise ValueError(f"Unexpected ShenStatic session ID: {session.session_id}")
        grouped.setdefault(parts[1], []).append(session)
    if len(grouped) < 2:
        raise ValueError("At least two ShenStatic users are required for a held-out split")

    users = np.array(sorted(grouped))
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    test_count = min(len(users) - 1, max(1, int(round(len(users) * test_fraction))))
    test_users = set(users[:test_count].tolist())
    training = [
        session for user, items in grouped.items() if user not in test_users
        for session in items
    ]
    testing = [
        session for user, items in grouped.items() if user in test_users
        for session in items
    ]
    return training, testing


def load_shen_session_file(
    path: str | Path,
    label: int = 0,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
    min_dt_ms: float = 1.0,
    timestamp_unit: str = "ms",
    skip_first_column: bool = True,
    session_id: str | None = None,
) -> SessionData:
    """Load one whitespace-separated Shen mouse trajectory file.

    Expected row format:
        event x y timestamp [additional event label]

    Event columns are ignored; only x, y, and timestamp are used.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    unit_to_ms = {
        "ms": 1.0,
        "s": 1000.0,
        "us": 0.001,
    }

    if timestamp_unit not in unit_to_ms:
        raise ValueError(
            "timestamp_unit must be 'ms', 's', or 'us'"
        )

    rows: list[tuple[float, float, float]] = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            minimum = 4 if skip_first_column else 3
            if len(parts) < minimum or (not skip_first_column and len(parts) != 3):
                raise ValueError(
                    f"{path}:{line_number}: expected at least {minimum} "
                    f"columns, found {len(parts)}"
                )

            try:
                if skip_first_column:
                    x_raw, y_raw, timestamp_raw = parts[1:4]
                else:
                    x_raw, y_raw, timestamp_raw = parts

                x = float(x_raw)
                y = float(y_raw)
                timestamp = (
                    float(timestamp_raw) * unit_to_ms[timestamp_unit]
                )

            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid numeric data"
                ) from error

            if not np.isfinite([timestamp, x, y]).all():
                raise ValueError(
                    f"{path}:{line_number}: non-finite data"
                )

            rows.append((timestamp, x, y))

    if len(rows) < 4:
        raise ValueError(
            f"{path}: fewer than four valid trajectory events"
        )

    data = np.asarray(rows, dtype=np.float64)

    user_id = path.parent.parent.name if path.parent.name.lower() == "rawdata" else path.parent.name
    session_id = session_id or f"shen/{user_id}/{path.stem}"

    session = clean_session(
        {
            "session_id": session_id,
            "t": data[:, 0],
            "x": data[:, 1],
            "y": data[:, 2],
        },
        min_dt_ms=min_dt_ms,
    )

    result = build_track_a_features(
        session,
        label=label,
        normalize=normalize,
        screen_width=screen_width,
        screen_height=screen_height,
    )

    if result is None:
        raise ValueError(
            f"{path}: too few usable points after cleaning"
        )

    return result


def load_shen_sessions(
    directory: str | Path,
    label: int = 0,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
    min_dt_ms: float = 1.0,
    timestamp_unit: str = "ms",
    skip_first_column: bool = True,
    user_ids: set[str] | None = None,
) -> list[SessionData]:
    """Load all text-based Shen session files in a directory tree."""

    directory = Path(directory)

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Shen session directory does not exist: {directory}"
        )

    paths = []
    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".dat", ".csv"}:
            continue
        relative = path.relative_to(directory)
        user_id = (
            directory.name
            if relative.parts[0].lower() == "rawdata"
            else relative.parts[0] if len(relative.parts) > 1 else path.parent.name
        )
        if user_ids is None or user_id in user_ids:
            paths.append(path)
    paths.sort()

    if not paths:
        raise FileNotFoundError(
            f"No supported Shen session files found below {directory}"
        )

    sessions = []
    for path in paths:
        if path.stat().st_size == 0:
            warnings.warn(f"Skipping empty Shen session file: {path}", stacklevel=2)
            continue
        relative = path.relative_to(directory)
        if relative.parts[0].lower() == "rawdata":
            user_id = directory.name
            relative_session_path = relative
        else:
            user_id = relative.parts[0] if len(relative.parts) > 1 else path.parent.name
            relative_session_path = (
                Path(*relative.parts[1:]) if len(relative.parts) > 1 else Path(path.name)
            )
        sessions.append(
            load_shen_session_file(
                path,
                label=label,
                normalize=normalize,
                screen_width=screen_width,
                screen_height=screen_height,
                min_dt_ms=min_dt_ms,
                timestamp_unit=timestamp_unit,
                skip_first_column=skip_first_column,
                session_id=f"shen/{user_id}/{relative_session_path.with_suffix('').as_posix()}",
            )
        )
    if not sessions:
        raise ValueError(f"No non-empty Shen session files found below {directory}")
    return sessions
