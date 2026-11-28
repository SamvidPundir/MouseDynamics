from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.trajectory_features import clean_session, parse_session_file
from model.gbm_model import build_feature_table
from mope.data import load_delbot_records
from mope.data import read_phase1_annotations


@dataclass(frozen=True)
class GBMSession:
    session_id: str
    label: int
    family: str
    source: str
    x: np.ndarray
    y: np.ndarray
    t_seconds: np.ndarray

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"x": self.x, "y": self.y, "t": self.t_seconds}
        )


def load_phase1_sessions(
    root: str | Path,
    annotation_groups: list[str] | tuple[str, ...],
    split: str,
) -> list[GBMSession]:
    if split not in {"train", "test"}:
        raise ValueError("Phase-1 split must be 'train' or 'test'")
    if not annotation_groups:
        raise ValueError("At least one Phase-1 annotation group is required")
    root = Path(root)
    records: dict[str, GBMSession] = {}
    for group in annotation_groups:
        annotations = read_phase1_annotations(
            root / "data" / "phase1" / "annotations" / group / split
        )
        data_root = root / "data" / "phase1" / "data" / "mouse_movements" / group
        for session_id, label_name in annotations.items():
            if label_name not in {"human", "moderate_bot", "advanced_bot"}:
                raise ValueError(
                    f"{group}/{split}: unsupported Phase-1 label {label_name!r}"
                )
            label = int(label_name != "human")
            family = "human" if label == 0 else label_name
            path = data_root / session_id / "mouse_movements.json"
            if not path.is_file():
                raise FileNotFoundError(f"Annotated session data is missing: {path}")
            cleaned = clean_session(parse_session_file(path))
            if len(cleaned["x"]) < 3:
                raise ValueError(f"{session_id}: fewer than three usable events")
            record = GBMSession(
                session_id=session_id,
                label=label,
                family=family,
                source="phase1",
                x=np.asarray(cleaned["x"], dtype=np.float64),
                y=np.asarray(cleaned["y"], dtype=np.float64),
                t_seconds=np.asarray(cleaned["t"], dtype=np.float64) / 1000.0,
            )
            previous = records.get(session_id)
            if previous is not None:
                if (
                    previous.label != record.label
                    or previous.family != record.family
                    or not np.array_equal(previous.x, record.x)
                    or not np.array_equal(previous.y, record.y)
                    or not np.array_equal(previous.t_seconds, record.t_seconds)
                ):
                    raise ValueError(
                        f"Session {session_id!r} maps to conflicting Phase-1 records"
                    )
                continue
            records[session_id] = record
    if not records:
        raise ValueError("No Phase-1 sessions were loaded")
    return sorted(records.values(), key=lambda record: record.session_id)


def load_phase2_sessions(root: str | Path) -> tuple[list[GBMSession], dict[str, str]]:
    """Phase-2 web sessions, labelled by folder (humans/ vs bots/).

    Returns (sessions, group_of_session). Session ids are prefixed "p2:" to
    avoid collisions with Phase-1; source is "phase1" so the web task flag
    applies. Human sessions are grouped by `unique_id` (one user can own
    several sessions); each bot session is its own group. Note: the humans
    and bots were recorded on different servers and dates, a possible
    confound for any within-Phase-2 comparison.
    """
    from features.trajectory_features import parse_session_dict

    base = Path(root) / "data" / "phase2" / "data" / "mouse_movements"
    files = {"human": base / "humans" / "mouse_movements_humans.json",
             "moderate_bot": base / "bots" / "mouse_movements_moderate_bots.json",
             "advanced_bot": base / "bots" / "mouse_movements_advanced_bots.json"}
    sessions, groups = [], {}
    for family, path in files.items():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                # Phase-2 writes points as "[m(x,y)]" (Phase-1: "[x,y]"); route them
                # to the parser's m(x,y) fallback.
                parse_input = {**record, "total_behaviour": record.get("mousemove_total_behaviour", ""),
                               "mousemove_total_behaviour": ""}
                cleaned = clean_session(parse_session_dict(parse_input))
                if len(cleaned["x"]) < 3:
                    continue
                session_id = f"p2:{record['session_id']}"
                label = int(family != "human")
                sessions.append(GBMSession(
                    session_id=session_id, label=label, family=family, source="phase1",
                    x=np.asarray(cleaned["x"], dtype=np.float64),
                    y=np.asarray(cleaned["y"], dtype=np.float64),
                    t_seconds=np.asarray(cleaned["t"], dtype=np.float64) / 1000.0,
                ))
                groups[session_id] = (f"p2user:{record.get('unique_id')}" if label == 0
                                      else session_id)
    if len({s.session_id for s in sessions}) != len(sessions):
        raise ValueError("Duplicate Phase-2 session ids")
    return sessions, groups


def load_delbot_sessions(archive_path: str | Path) -> list[GBMSession]:
    records = load_delbot_records(archive_path)
    sessions = []
    for record in records:
        trajectory = record.trajectory
        scale = 20.0
        deltas = np.sinh(trajectory.features[:, 1:3].astype(np.float64)) * scale
        timestamps = trajectory.elapsed_seconds.astype(np.float64)
        if len(timestamps) > 1:
            timestamps[1:] = np.cumsum(
                np.expm1(trajectory.features[1:, 0].astype(np.float64))
            )
        x = np.cumsum(deltas[:, 0])
        y = np.cumsum(deltas[:, 1])
        sessions.append(
            GBMSession(
                session_id=record.session_id,
                label=record.label,
                family=record.family,
                source=record.source,
                x=x,
                y=y,
                t_seconds=timestamps,
            )
        )
    return sessions


def human_dt_pool(sessions: list[GBMSession], max_dt_s: float = 1.0) -> np.ndarray:
    """Positive inter-event intervals (seconds) of human sessions, for timing stress."""
    pools = [np.diff(s.t_seconds) for s in sessions if s.label == 0 and len(s.t_seconds) > 1]
    if not pools:
        raise ValueError("No human sessions to build an inter-event interval pool")
    dt = np.concatenate(pools)
    dt = dt[(dt > 0) & (dt <= max_dt_s)]
    if dt.size == 0:
        raise ValueError("Human interval pool is empty after filtering")
    return dt


def timing_jitter(session: GBMSession, dt_pool: np.ndarray, seed: int) -> GBMSession:
    """Keep the bot's path (x, y, event count) but replace its inter-event
    timing with intervals resampled from human sessions: an attacker who
    randomizes timing. Prefixes must be rebuilt from the returned session."""
    rng = np.random.default_rng(seed)
    t = np.empty_like(session.t_seconds, dtype=np.float64)
    t[0] = session.t_seconds[0]
    if len(t) > 1:
        t[1:] = t[0] + np.cumsum(rng.choice(dt_pool, size=len(t) - 1))
    return GBMSession(
        session_id=session.session_id,
        label=session.label,
        family=session.family,
        source=session.source,
        x=session.x.copy(),
        y=session.y.copy(),
        t_seconds=t,
    )


def stable_seed(text: str, seed: int) -> int:
    """Deterministic per-session seed (Python's hash() is salted per process)."""
    import zlib

    return (zlib.crc32(text.encode("utf-8")) + 1_000_003 * seed) % (2**32)


def make_feature_table(sessions: list[GBMSession]) -> pd.DataFrame:
    frames = {session.session_id: session.as_frame() for session in sessions}
    labels = {session.session_id: session.label for session in sessions}
    table = build_feature_table(frames, labels)
    metadata = {
        session.session_id: {
            "family": session.family,
            "source": session.source,
        }
        for session in sessions
    }
    table["family"] = table["session_id"].map(
        lambda session_id: metadata[session_id]["family"]
    )
    table["source"] = table["session_id"].map(
        lambda session_id: metadata[session_id]["source"]
    )
    return table
