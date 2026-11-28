from __future__ import annotations

import csv
import json
import tarfile
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from features.trajectory_features import clean_session, parse_session_file
from mope.features import CausalTrajectory, build_causal_trajectory


@dataclass(frozen=True)
class TrajectoryRecord:
    trajectory: CausalTrajectory
    label: int
    source: str
    family: str
    group_id: str

    @property
    def session_id(self) -> str:
        return self.trajectory.session_id


def _record_from_arrays(
    session_id: str,
    group_id: str,
    source: str,
    family: str,
    label: int,
    x: np.ndarray,
    y: np.ndarray,
    timestamps_ms: np.ndarray,
    coordinate_scale_px: float,
) -> TrajectoryRecord:
    cleaned = clean_session(
        {
            "session_id": session_id,
            "x": np.asarray(x, dtype=np.float64),
            "y": np.asarray(y, dtype=np.float64),
            "t": np.asarray(timestamps_ms, dtype=np.float64),
        }
    )
    if len(cleaned["x"]) < 2:
        raise ValueError(f"{session_id}: fewer than two usable events")
    trajectory = build_causal_trajectory(
        session_id,
        cleaned["x"],
        cleaned["y"],
        cleaned["t"],
        coordinate_scale_px,
    )
    return TrajectoryRecord(trajectory, label, source, family, group_id)


def read_phase1_annotations(path: Path) -> dict[str, str]:
    annotations: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid phase-1 annotation at {path}:{line_number}")
        session_id, label = parts
        if session_id in annotations:
            raise ValueError(f"Duplicate session ID {session_id!r} in {path}")
        annotations[session_id] = label
    if not annotations:
        raise ValueError(f"No annotations found in {path}")
    return annotations


def load_phase1_records(
    root: str | Path,
    annotation_groups: Iterable[str],
    split: str = "train",
    coordinate_scale_px: float = 20.0,
) -> list[TrajectoryRecord]:
    root = Path(root)
    if split not in {"train", "test"}:
        raise ValueError("Phase-1 split must be 'train' or 'test'")
    records: dict[str, TrajectoryRecord] = {}
    for group in annotation_groups:
        annotation_path = root / "data" / "phase1" / "annotations" / group / split
        data_root = root / "data" / "phase1" / "data" / "mouse_movements" / group
        annotations = read_phase1_annotations(annotation_path)
        for session_id, label_name in annotations.items():
            label = 0 if label_name == "human" else 1
            family = "human" if label == 0 else label_name
            session_path = data_root / session_id / "mouse_movements.json"
            if not session_path.is_file():
                raise FileNotFoundError(f"Annotated session data is missing: {session_path}")
            parsed = clean_session(parse_session_file(session_path))
            record = _record_from_arrays(
                session_id=session_id,
                group_id=f"phase1:{session_id}",
                source="phase1",
                family=family,
                label=label,
                x=parsed["x"],
                y=parsed["y"],
                timestamps_ms=parsed["t"],
                coordinate_scale_px=coordinate_scale_px,
            )
            previous = records.get(session_id)
            if previous is not None:
                if previous.label != record.label or not _same_trajectory(
                    previous.trajectory, record.trajectory
                ):
                    raise ValueError(
                        f"Session ID {session_id!r} maps to conflicting phase-1 records"
                    )
                if previous.family != record.family and label == 1:
                    raise ValueError(
                        f"Bot session {session_id!r} has conflicting family labels"
                    )
                continue
            records[session_id] = record
    if not records:
        raise ValueError("No phase-1 sessions were loaded")
    return list(records.values())


def load_delbot_records(
    archive_path: str | Path,
    coordinate_scale_px: float = 20.0,
) -> list[TrajectoryRecord]:
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"DELBOT archive does not exist: {archive_path}")
    manifest_path = archive_path.parent / "sessions.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"DELBOT session manifest does not exist: {manifest_path}")

    folder_labels = {
        "circles_human_pc1": (0, "human"),
        "circles_human_pc2": (0, "human"),
        "circles_human_pc2_pad": (0, "human"),
        "circles_human_tel": (0, "human"),
        "circles_human_vm": (0, "human"),
        "circles_human_fast": (0, "human"),
        "circles_bot_gan": (1, "gan"),
        "circles_bot_pynput": (1, "pynput"),
        "circles_bot_pyhm": (1, "pyhm"),
        "circles_bot_naturalmousemotion": (1, "naturalmousemotion"),
    }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {"human", "bot"}:
        raise ValueError(f"{manifest_path}: expected exactly human and bot path lists")

    expected: dict[str, tuple[int, str]] = {}
    for label_name, label in (("human", 0), ("bot", 1)):
        paths = manifest[label_name]
        if not isinstance(paths, list) or not all(isinstance(item, str) for item in paths):
            raise ValueError(f"{manifest_path}: {label_name} must be a list of paths")
        for listed_path in paths:
            parts = PurePosixPath(listed_path.replace("\\", "/")).parts
            if len(parts) < 2:
                raise ValueError(f"{manifest_path}: invalid DELBOT path {listed_path!r}")
            archive_name = "/".join(parts[-2:])
            folder = parts[-2]
            folder_label = folder_labels.get(folder)
            if folder_label is None or folder_label[0] != label:
                raise ValueError(
                    f"{manifest_path}: unexpected {label_name} category in {listed_path!r}"
                )
            if archive_name in expected:
                raise ValueError(f"{manifest_path}: duplicate path {archive_name!r}")
            expected[archive_name] = folder_label
    if not expected:
        raise ValueError(f"{manifest_path}: no DELBOT sessions are listed")

    records = []
    seen: set[str] = set()
    dropped_events = 0
    reference_width, reference_height = 1536.0, 864.0
    with tarfile.open(archive_path, mode="r|*") as archive:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith(".txt"):
                continue
            archive_name = member.name[2:] if member.name.startswith("./") else member.name
            if archive_name not in expected:
                raise ValueError(f"Unindexed DELBOT trajectory in archive: {member.name}")
            if archive_name in seen:
                raise ValueError(f"Duplicate DELBOT trajectory in archive: {archive_name}")
            seen.add(archive_name)
            label, family = expected[archive_name]
            folder = PurePosixPath(archive_name).parent.name
            extracted = archive.extractfile(member)
            if extracted is None:
                raise ValueError(f"Cannot read DELBOT trajectory: {member.name}")

            resolution: tuple[float, float] | None = None
            points: list[tuple[float, float, float]] = []
            for line_number, line in enumerate(
                extracted.read().decode("utf-8-sig").splitlines(), 1
            ):
                line = line.strip()
                if not line:
                    continue
                if line.lower().startswith("resolution:"):
                    if resolution is not None:
                        raise ValueError(f"{member.name}:{line_number}: duplicate resolution")
                    try:
                        width, height = map(
                            float, line.split(":", 1)[1].split(",")
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"{member.name}:{line_number}: invalid resolution"
                        ) from error
                    if not np.isfinite([width, height]).all() or min(width, height) <= 0:
                        raise ValueError(f"{member.name}:{line_number}: invalid resolution")
                    resolution = (width, height)
                    continue

                fields = line.split(",")
                if len(fields) != 4:
                    raise ValueError(
                        f"{member.name}:{line_number}: expected timestamp,type,x,y"
                    )
                timestamp_text, event_type, x_text, y_text = fields
                if event_type not in {
                    "Pressed", "Released", "Move",
                    "PressedTouch", "ReleasedTouch", "MoveTouch",
                }:
                    raise ValueError(
                        f"{member.name}:{line_number}: unsupported event type {event_type!r}"
                    )
                if event_type not in {"Move", "MoveTouch"}:
                    continue
                try:
                    timestamp, x, y = map(float, (timestamp_text, x_text, y_text))
                except ValueError as error:
                    raise ValueError(
                        f"{member.name}:{line_number}: invalid movement values"
                    ) from error
                if not np.isfinite([timestamp, x, y]).all():
                    raise ValueError(
                        f"{member.name}:{line_number}: non-finite movement values"
                    )
                points.append((timestamp, x, y))

            if resolution is None:
                raise ValueError(f"{member.name}: missing resolution header")
            if len(points) < 2:
                raise ValueError(f"{member.name}: fewer than two move events")

            data = np.asarray(points, dtype=np.float64)
            if np.all((data[:, 1:] >= 0.0) & (data[:, 1:] <= 1.0)):
                data[:, 1] *= reference_width
                data[:, 2] *= reference_height
            else:
                width, height = resolution
                data[:, 1] *= reference_width / width
                data[:, 2] *= reference_height / height

            cleaned = clean_session(
                {
                    "session_id": archive_name,
                    "x": data[:, 1],
                    "y": data[:, 2],
                    "t": data[:, 0],
                }
            )
            dropped_events += len(data) - len(cleaned["t"])
            if len(cleaned["t"]) < 2:
                raise ValueError(
                    f"{member.name}: fewer than two events remain after timestamp cleanup"
                )
            session_id = f"delbot/{archive_name}"
            records.append(
                _record_from_arrays(
                    session_id=session_id,
                    group_id=f"delbot:{label}:{folder}",
                    source=f"delbot:{folder}",
                    family=family,
                    label=label,
                    x=cleaned["x"],
                    y=cleaned["y"],
                    timestamps_ms=cleaned["t"],
                    coordinate_scale_px=coordinate_scale_px,
                )
            )

    missing = set(expected) - seen
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        raise ValueError(
            f"DELBOT manifest references {len(missing)} missing archive file(s): {examples}"
        )
    if dropped_events:
        warnings.warn(
            f"DELBOT timestamp cleanup removed {dropped_events} non-increasing "
            "or sub-millisecond movement event(s)",
            RuntimeWarning,
            stacklevel=2,
        )
    return sorted(records, key=lambda record: record.session_id)


def _same_trajectory(left: CausalTrajectory, right: CausalTrajectory) -> bool:
    return (
        np.array_equal(left.features, right.features)
        and np.array_equal(left.incoming_targets, right.incoming_targets)
        and np.array_equal(left.elapsed_seconds, right.elapsed_seconds)
    )


def load_balabit_human_records(
    directory: str | Path,
    coordinate_scale_px: float = 20.0,
) -> list[TrajectoryRecord]:
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Balabit training directory does not exist: {directory}")
    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.name.startswith("session_")
    )
    if not paths:
        raise FileNotFoundError(f"No Balabit session files found below {directory}")

    records = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns = {name.strip().lower() for name in (reader.fieldnames or [])}
            required = {"record timestamp", "x", "y"}
            if missing := required - columns:
                raise ValueError(f"{path}: missing Balabit columns {sorted(missing)}")
            rows = []
            for line_number, row in enumerate(reader, 2):
                normalized = {
                    key.strip().lower(): value
                    for key, value in row.items()
                    if key is not None
                }
                try:
                    timestamp = float(normalized["record timestamp"]) * 1000.0
                    x = float(normalized["x"])
                    y = float(normalized["y"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: invalid Balabit event") from error
                if not np.isfinite([timestamp, x, y]).all():
                    raise ValueError(f"{path}:{line_number}: non-finite Balabit event")
                rows.append((x, y, timestamp))
        if len(rows) < 2:
            raise ValueError(f"{path}: fewer than two Balabit events")
        data = np.asarray(rows, dtype=np.float64)
        user = path.parent.name
        session_id = f"balabit/{user}/{path.stem}"
        records.append(
            _record_from_arrays(
                session_id,
                group_id=f"balabit:{user}",
                source="balabit",
                family="human",
                label=0,
                x=data[:, 0],
                y=data[:, 1],
                timestamps_ms=data[:, 2],
                coordinate_scale_px=coordinate_scale_px,
            )
        )
    return records


def load_shen_human_records(
    directory: str | Path,
    coordinate_scale_px: float = 20.0,
    timestamp_unit: str = "ms",
    skip_first_column: bool = True,
) -> list[TrajectoryRecord]:
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"ShenStatic directory does not exist: {directory}")
    candidate_roots = [
        candidate
        for candidate in (
            directory / "shen-static" / "data",
            directory / "data",
        )
        if candidate.is_dir()
    ]
    if len(candidate_roots) > 1:
        raise ValueError(
            f"Ambiguous ShenStatic data roots below {directory}: {candidate_roots}"
        )
    if candidate_roots:
        directory = candidate_roots[0]
    units_to_ms = {"ms": 1.0, "s": 1000.0, "us": 0.001}
    if timestamp_unit not in units_to_ms:
        raise ValueError("timestamp_unit must be 'ms', 's', or 'us'")
    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".dat", ".csv"}
    )
    if not paths:
        raise FileNotFoundError(f"No ShenStatic trajectory files found below {directory}")

    records = []
    empty_files = 0
    for path in paths:
        rows = []
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                values = line.split()
                if skip_first_column:
                    if len(values) < 4:
                        raise ValueError(
                            f"{path}:{line_number}: expected event, x, y, timestamp"
                        )
                    values = values[1:4]
                elif len(values) != 3:
                    raise ValueError(f"{path}:{line_number}: expected x, y, timestamp")
                try:
                    x, y, timestamp = map(float, values)
                except ValueError as error:
                    raise ValueError(f"{path}:{line_number}: invalid ShenStatic event") from error
                if not np.isfinite([x, y, timestamp]).all():
                    raise ValueError(f"{path}:{line_number}: non-finite ShenStatic event")
                rows.append((x, y, timestamp * units_to_ms[timestamp_unit]))
        if not rows:
            empty_files += 1
            continue
        if len(rows) < 2:
            raise ValueError(f"{path}: fewer than two ShenStatic events")
        relative = path.relative_to(directory)
        parts = relative.parts
        if directory.name.lower() == "rawdata":
            user = directory.parent.name
            relative_session = relative
        else:
            if len(parts) < 2:
                raise ValueError(
                    f"{path}: expected a user directory below ShenStatic data root {directory}"
                )
            user = parts[0]
            relative_session = Path(*parts[1:])
        data = np.asarray(rows, dtype=np.float64)
        session_id = f"shen/{user}/{relative_session.with_suffix('').as_posix()}"
        records.append(
            _record_from_arrays(
                session_id,
                group_id=f"shen:{user}",
                source="shenstatic",
                family="human",
                label=0,
                x=data[:, 0],
                y=data[:, 1],
                timestamps_ms=data[:, 2],
                coordinate_scale_px=coordinate_scale_px,
            )
        )
    if empty_files:
        warnings.warn(
            f"Skipped {empty_files} empty ShenStatic session file(s) below {directory}",
            RuntimeWarning,
            stacklevel=2,
        )
    if not records:
        raise ValueError(f"No usable ShenStatic sessions found below {directory}")
    return records


def split_records(
    records: list[TrajectoryRecord],
    validation_fraction: float = 0.15,
    calibration_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[list[TrajectoryRecord], list[TrajectoryRecord], list[TrajectoryRecord]]:
    if validation_fraction <= 0 or calibration_fraction <= 0:
        raise ValueError("Validation and calibration fractions must be positive")
    if validation_fraction + calibration_fraction >= 1:
        raise ValueError("Validation plus calibration fractions must be below one")
    groups_by_label: dict[int, dict[str, list[TrajectoryRecord]]] = {0: {}, 1: {}}
    for record in records:
        groups_by_label[record.label].setdefault(record.group_id, []).append(record)
    if not groups_by_label[0] or not groups_by_label[1]:
        raise ValueError("Both human and bot sessions are required")

    rng = np.random.default_rng(seed)
    partitions: tuple[list[TrajectoryRecord], list[TrajectoryRecord], list[TrajectoryRecord]] = (
        [], [], []
    )
    for label, grouped in groups_by_label.items():
        group_ids = np.asarray(sorted(grouped), dtype=object)
        if len(group_ids) < 3:
            raise ValueError(f"At least three independent groups are required for label {label}")
        rng.shuffle(group_ids)
        validation_count = max(1, int(round(len(group_ids) * validation_fraction)))
        calibration_count = max(1, int(round(len(group_ids) * calibration_fraction)))
        while validation_count + calibration_count >= len(group_ids):
            if validation_count >= calibration_count:
                validation_count -= 1
            else:
                calibration_count -= 1
        validation_groups = set(group_ids[:validation_count])
        calibration_groups = set(
            group_ids[validation_count : validation_count + calibration_count]
        )
        for group_id, items in grouped.items():
            if group_id in validation_groups:
                partitions[1].extend(items)
            elif group_id in calibration_groups:
                partitions[2].extend(items)
            else:
                partitions[0].extend(items)
    return partitions


class PrefixDataset(Dataset):
    def __init__(
        self,
        records: list[TrajectoryRecord],
        prefix_seconds: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0),
    ):
        if not records:
            raise ValueError("PrefixDataset requires at least one trajectory")
        if not prefix_seconds or any(value <= 0 for value in prefix_seconds):
            raise ValueError("prefix_seconds must contain positive cutoffs")
        self.records = records
        self.prefix_seconds = tuple(float(value) for value in prefix_seconds)
        self.items = [
            (session_index, prefix_index)
            for session_index in range(len(records))
            for prefix_index in range(len(self.prefix_seconds))
        ]
        self.indices_by_session: dict[int, list[int]] = {}
        self.sessions_by_group: dict[tuple[int, str, str], list[int]] = {}
        for item_index, (session_index, _) in enumerate(self.items):
            self.indices_by_session.setdefault(session_index, []).append(item_index)
        for session_index, record in enumerate(records):
            group = (record.label, record.source, record.family)
            self.sessions_by_group.setdefault(group, []).append(session_index)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        session_index, prefix_index = self.items[index]
        record = self.records[session_index]
        trajectory = record.trajectory
        cutoff = self.prefix_seconds[prefix_index]
        end = int(np.searchsorted(trajectory.elapsed_seconds, cutoff, side="right"))
        end = max(1, min(end, len(trajectory.elapsed_seconds)))
        return {
            "features": torch.from_numpy(trajectory.features[:end]),
            "incoming_targets": torch.from_numpy(trajectory.incoming_targets[:end]),
            "target_mask": torch.from_numpy(trajectory.target_mask[:end]),
            "elapsed_seconds": torch.from_numpy(trajectory.elapsed_seconds[:end]),
            "label": torch.tensor(float(record.label)),
            "session_index": torch.tensor(session_index, dtype=torch.long),
            "prefix_seconds": torch.tensor(cutoff, dtype=torch.float32),
            "session_id": record.session_id,
            "source": record.source,
            "family": record.family,
        }


class SessionBalancedPrefixSampler(Sampler[list[int]]):
    """Balance labels, sources and families while sampling sessions, not windows."""

    def __init__(self, dataset: PrefixDataset, batch_size: int, seed: int = 0):
        if batch_size < 4:
            raise ValueError("batch_size must be at least four for two-class session batches")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.sessions_per_class = batch_size // 2
        self.group_sessions: dict[int, dict[tuple[str, str], list[int]]] = {0: {}, 1: {}}
        for (label, source, family), sessions in dataset.sessions_by_group.items():
            self.group_sessions[label][(source, family)] = sessions
        if not self.group_sessions[0] or not self.group_sessions[1]:
            raise ValueError("Session-balanced batches require both classes")
        smallest_class = min(
            sum(map(len, groups.values())) for groups in self.group_sessions.values()
        )
        self.num_batches = max(1, int(np.ceil(smallest_class / self.sessions_per_class)))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        sessions_by_label: dict[int, list[int]] = {}
        sessions_per_epoch = self.num_batches * self.sessions_per_class
        for label, groups in self.group_sessions.items():
            group_keys = list(groups)
            rng.shuffle(group_keys)
            queues = {}
            for group_key in group_keys:
                sessions = list(groups[group_key])
                rng.shuffle(sessions)
                queues[group_key] = sessions

            ordered_sessions = []
            while any(queues.values()):
                for group_key in group_keys:
                    if queues[group_key]:
                        ordered_sessions.append(queues[group_key].pop())

            sessions = list(ordered_sessions)
            if len(sessions) > sessions_per_epoch:
                sessions = sessions[:sessions_per_epoch]
            while len(sessions) < sessions_per_epoch:
                repeated = list(ordered_sessions)
                rng.shuffle(repeated)
                sessions.extend(repeated[: sessions_per_epoch - len(sessions)])
            sessions_by_label[label] = sessions

        for batch_index in range(self.num_batches):
            batch: list[int] = []
            for label in (0, 1):
                start = batch_index * self.sessions_per_class
                stop = start + self.sessions_per_class
                for session in sessions_by_label[label][start:stop]:
                    prefix_item = int(rng.choice(self.dataset.indices_by_session[session]))
                    batch.append(prefix_item)
            rng.shuffle(batch)
            yield batch


def collate_prefix_batch(items: list[dict]) -> dict[str, torch.Tensor | list[str]]:
    if not items:
        raise ValueError("Cannot collate an empty prefix batch")
    max_length = max(item["features"].shape[0] for item in items)
    batch_size = len(items)
    feature_dim = items[0]["features"].shape[1]
    features = torch.zeros(batch_size, max_length, feature_dim, dtype=torch.float32)
    targets = torch.zeros(batch_size, max_length, 3, dtype=torch.float32)
    elapsed = torch.zeros(batch_size, max_length, dtype=torch.float32)
    target_mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
    padding_mask = torch.ones(batch_size, max_length, dtype=torch.bool)
    for row, item in enumerate(items):
        length = item["features"].shape[0]
        features[row, :length] = item["features"]
        targets[row, :length] = item["incoming_targets"]
        elapsed[row, :length] = item["elapsed_seconds"]
        target_mask[row, :length] = item["target_mask"]
        padding_mask[row, :length] = False
    return {
        "features": features,
        "incoming_targets": targets,
        "target_mask": target_mask,
        "elapsed_seconds": elapsed,
        "padding_mask": padding_mask,
        "labels": torch.stack([item["label"] for item in items]),
        "session_indices": torch.stack([item["session_index"] for item in items]),
        "prefix_seconds": torch.stack([item["prefix_seconds"] for item in items]),
        "session_ids": [item["session_id"] for item in items],
        "sources": [item["source"] for item in items],
        "families": [item["family"] for item in items],
    }
