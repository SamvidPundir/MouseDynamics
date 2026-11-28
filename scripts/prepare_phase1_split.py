"""Validate and stage the official phase1 human/moderate-bot split."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


def read_annotations(path: Path, bot_label: str) -> dict[str, str]:
    label_to_class = {"human": "human", bot_label: "bot"}
    annotations: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or parts[1] not in label_to_class:
            raise ValueError(f"Invalid annotation at {path}:{line_number}: {line!r}")
        session_id, label = parts
        if session_id in annotations:
            raise ValueError(f"Duplicate session ID {session_id!r} in {path}")
        annotations[session_id] = label
    return annotations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Dataset workspace root")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory for staged split")
    parser.add_argument("--annotation_group", required=True, help="Phase1 annotation/data directory name")
    parser.add_argument("--bot_label", required=True, help="Bot label used in the annotation files")
    parser.add_argument("--copy", action="store_true", help="Copy sessions after validation (default: validate only)")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir.resolve()
    annotation_root = root / "data" / "phase1" / "annotations" / args.annotation_group
    source_root = root / "data" / "phase1" / "data" / "mouse_movements" / args.annotation_group
    splits = {name: read_annotations(annotation_root / name, args.bot_label) for name in ("train", "test")}
    label_to_class = {"human": "human", args.bot_label: "bot"}

    overlap = set(splits["train"]) & set(splits["test"])
    if overlap:
        raise ValueError(f"Session IDs occur in both train and test: {sorted(overlap)}")
    if out_dir == root or out_dir in root.parents:
        raise ValueError("Output directory must not be the dataset root or one of its parents")

    sources: dict[str, dict[str, Path]] = {}
    for split, annotations in splits.items():
        sources[split] = {}
        for session_id, label in annotations.items():
            source = source_root / session_id / "mouse_movements.json"
            if not source.is_file():
                raise FileNotFoundError(f"Missing source session: {source}")
            sources[split][session_id] = source

    print(f"Official train/test overlap: {len(overlap)} (expected 0)")
    for split, annotations in splits.items():
        counts = Counter(annotations.values())
        print(f"{split}: {len(annotations)} sessions; human={counts['human']}, {args.bot_label}={counts[args.bot_label]}")

    if not args.copy:
        print("Validation only; pass --copy to stage the files.")
        return

    manifest_path = out_dir / "manifest.json"
    destinations = [
        out_dir / split / label_to_class[label] / f"{session_id}.json"
        for split, annotations in splits.items()
        for session_id, label in annotations.items()
    ]
    existing = [path for path in [*destinations, manifest_path] if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing staged output: {existing[0]}")

    manifest = {"splits": {split: {} for split in splits}}
    for split, annotations in splits.items():
        for session_id, label in annotations.items():
            class_dir = label_to_class[label]
            destination = out_dir / split / class_dir / f"{session_id}.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sources[split][session_id], destination)
            manifest["splits"][split][session_id] = {
                "label": label,
                "path": destination.relative_to(out_dir).as_posix(),
            }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Staged dataset and manifest: {out_dir}")


if __name__ == "__main__":
    main()