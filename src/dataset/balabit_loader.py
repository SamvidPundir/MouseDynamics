from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from preprocessing.track_a_features import SessionData, build_track_a_features
from features.trajectory_features import clean_session


_REQUIRED_COLUMNS = {
    "record timestamp",
    "x",
    "y",
}


def load_balabit_session_file(
    path: str | Path,
    label: int = 0,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
    min_dt_ms: float = 1.0,
) -> SessionData:
    """Load one Balabit event CSV into the shared trajectory feature format.

    Balabit timestamps are elapsed seconds. The record timestamp is used as
    the event clock and converted to milliseconds for the existing pipeline.
    Button and state columns are intentionally not modeled by Track A.
    """
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = {column.strip().lower() for column in (reader.fieldnames or [])}
        missing = _REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"{path}: missing required Balabit columns: {sorted(missing)}")

        rows: list[tuple[float, float, float]] = []
        for line_number, row in enumerate(reader, start=2):
            normalized_row = {
                key.strip().lower(): value
                for key, value in row.items()
                if key is not None
            }
            try:
                timestamp_s = float(normalized_row["record timestamp"])
                x = float(normalized_row["x"])
                y = float(normalized_row["y"])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{path}:{line_number}: invalid timestamp or coordinates") from error
            if not np.isfinite((timestamp_s, x, y)).all():
                raise ValueError(f"{path}:{line_number}: non-finite timestamp or coordinates")
            rows.append((timestamp_s * 1000.0, x, y))

    if len(rows) < 4:
        raise ValueError(f"{path}: fewer than four valid trajectory events")

    data = np.asarray(rows, dtype=np.float64)
    session_id = f"balabit/{path.parent.name}/{path.stem}"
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
        raise ValueError(f"{path}: too few usable points after timestamp cleaning")
    return result


def load_balabit_sessions(
    directory: str | Path,
    label: int = 0,
    normalize: str = "session",
    screen_width: float | None = None,
    screen_height: float | None = None,
    min_dt_ms: float = 1.0,
) -> list[SessionData]:
    """Load Balabit session files below a split directory such as training_files."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Balabit session directory does not exist: {directory}")

    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.name.startswith("session_")
        and path.suffix.lower() in {"", ".csv"}
    )
    if not paths:
        raise FileNotFoundError(f"No Balabit session files found below {directory}")

    return [
        load_balabit_session_file(
            path,
            label=label,
            normalize=normalize,
            screen_width=screen_width,
            screen_height=screen_height,
            min_dt_ms=min_dt_ms,
        )
        for path in paths
    ]
