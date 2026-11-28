from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from preprocessing.track_a_features import SessionData, build_track_a_features


def _parse_hws_sampling_rate(path: Path) -> float:
    """Read the sampling frequency from a .hws or .ana metadata file."""
    if not path.exists():
        return 180.0

    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if "FrequenceEchantillonage" in line or "Frequency" in line:
            match = re.search(r"(\d+(?:\.\d+)?)", line)
            if match:
                return float(match.group(1))
    return 180.0


def load_db_gan_sessions(
    raw_dir: str | Path,
    neuromotor_dir: str | Path,
    label: int = 1,
    normalize: str = "viewport",
    screen_width: float | None = None,
    screen_height: float | None = None,
) -> list[SessionData]:
    """Load BeCAPTCHA DB_GAN synthetic trajectories as bot-like sessions.

    The DB_GAN raw files are x/y point lists with no explicit timestamp vector.
    We reconstruct time from the sampling metadata in the matching .hws file and
    build a standard session dictionary expected by the existing Track A pipeline.
    """
    raw_dir = Path(raw_dir)
    neuromotor_dir = Path(neuromotor_dir)

    sessions: list[SessionData] = []
    for txt_path in sorted(raw_dir.glob("*.txt")):
        if txt_path.stat().st_size == 0:
            continue

        stem = txt_path.stem
        hws_path = neuromotor_dir / f"{stem}.hws"
        if not hws_path.exists():
            hws_path = neuromotor_dir / f"{stem}.ana"
        if not hws_path.exists():
            hws_path = None

        try:
            arr = np.loadtxt(txt_path, ndmin=2)
        except ValueError:
            continue

        if arr.size == 0 or arr.shape[1] < 2:
            continue

        x = arr[:, 0].astype(np.float64)
        y = arr[:, 1].astype(np.float64)
        freq_hz = _parse_hws_sampling_rate(hws_path) if hws_path is not None else 180.0
        t = np.arange(len(x), dtype=np.float64) * (1000.0 / max(freq_hz, 1e-8))

        session = {"session_id": stem, "x": x, "y": y, "t": t}
        sd = build_track_a_features(
            session,
            label=label,
            normalize=normalize,
            screen_width=screen_width,
            screen_height=screen_height,
        )
        if sd is not None:
            sessions.append(sd)

    return sessions
