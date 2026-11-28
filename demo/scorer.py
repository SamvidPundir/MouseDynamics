"""Sliding-window bot scoring for the live demo.

Scores the most recent W seconds of cursor events (W in 0.5/1/2 s) with the
final multi-task GBM and MIM-Net, using the same causal prefix feature code as
training. Events are (x_px, y_px, t_ms) in page coordinates, which matches the
Phase-1 web recordings (~17 ms browser sampling, pixel coordinates).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from scripts.gbm_pipeline import GBMSession  # noqa: E402
from scripts.train_multitask_gbm import task_of_source  # noqa: E402
from model.gbm_model import TASK_CODES, TASK_COLUMN, extract_kinematic_features, predict  # noqa: E402

WINDOWS_S = (0.5, 1.0, 2.0)
TASK_SOURCES = {"web": "phase1", "circle": "delbot:demo"}
WINDOW_MARGIN_S = 0.15  # take a little more than W so the W-second prefix exists


def clean_events(events) -> np.ndarray:
    """(N, 3) float array, timestamps strictly increasing by >= 1 ms."""
    array = np.asarray(events, dtype=np.float64).reshape(-1, 3)
    array = array[np.all(np.isfinite(array), axis=1)]
    if len(array) == 0:
        return array
    array = array[np.argsort(array[:, 2], kind="stable")]
    keep = [0]
    for i in range(1, len(array)):
        if array[i, 2] - array[keep[-1], 2] >= 1.0:
            keep.append(i)
    return array[keep]


def window_session(events: np.ndarray, end_ms: float, window_s: float, task: str,
                   session_id: str) -> GBMSession | None:
    start = end_ms - (window_s + WINDOW_MARGIN_S) * 1000.0
    rows = events[(events[:, 2] >= start) & (events[:, 2] <= end_ms)]
    if len(rows) < 4 or (rows[-1, 2] - rows[0, 2]) < window_s * 1000.0:
        return None
    return GBMSession(
        session_id=session_id,
        label=0,
        family="demo",
        source=TASK_SOURCES[task],
        x=rows[:, 0].copy(),
        y=rows[:, 1].copy(),
        t_seconds=(rows[:, 2] - rows[0, 2]) / 1000.0,
    )


class DemoScorer:
    def __init__(self, gbm_dir: Path, mimnet_checkpoint: Path | None):
        import lightgbm as lgb

        self.gbm_meta = json.loads((gbm_dir / "metadata.json").read_text(encoding="utf-8"))
        self.gbm = lgb.Booster(model_file=str(gbm_dir / self.gbm_meta["model_file"]))
        self.mimnet = None
        if mimnet_checkpoint is not None and mimnet_checkpoint.is_file():
            self._load_mimnet(mimnet_checkpoint)

    def _load_mimnet(self, path: Path) -> None:
        import torch

        from dataset.dataset import FeatureStats, RawCoordinateStats
        from model.mim_net import MIMNet

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = MIMNet(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        stats = checkpoint["feature_stats"]
        saved = checkpoint.get("args", {})
        self.mimnet = {
            "model": model,
            "fit": {
                "feature_stats": FeatureStats(stats["mean"], stats["std"],
                                              stats["aux_mean"], stats["aux_std"]),
                "raw_stats": RawCoordinateStats(checkpoint["raw_stats"]["mean"],
                                                checkpoint["raw_stats"]["std"]),
            },
            "args": argparse.Namespace(
                normalize=saved.get("normalize", "session"),
                screen_width=saved.get("screen_width"),
                screen_height=saved.get("screen_height"),
                window_len=saved.get("window_len", 128),
                batch_size=64,
            ),
            "path": str(path),
        }

    @property
    def models(self) -> list[str]:
        return ["gbm"] + (["mimnet"] if self.mimnet else [])

    def score_items(self, items: list[tuple[GBMSession, float]]) -> dict[str, np.ndarray]:
        """Score (window session, W) pairs; NaN where a window has no valid prefix."""
        out = {name: np.full(len(items), np.nan) for name in self.models}
        if not items:
            return out
        # Same per-prefix feature function as build_feature_table, but only at
        # the one prefix each window needs (the full grid is wasted work live).
        rows, positions = [], []
        for i, (session, window) in enumerate(items):
            feats = extract_kinematic_features(session.x, session.y, session.t_seconds,
                                               prefix_seconds=window)
            if feats.get("valid", False):
                feats["prefix_seconds"] = window
                feats[TASK_COLUMN] = TASK_CODES[task_of_source(session.source)]
                rows.append(feats)
                positions.append(i)
        if rows:
            probabilities = predict(self.gbm, pd.DataFrame(rows), self.gbm_meta["feature_columns"])
            out["gbm"][positions] = probabilities
        if self.mimnet:
            import torch

            from scripts.train_multitask_mimnet import build_examples, gather, score

            examples_by_parent = {}
            for session, window in items:
                examples_by_parent.update(build_examples([session], (window,), self.mimnet["args"]))
            ids = [s.session_id for s, _ in items if s.session_id in examples_by_parent]
            if ids:
                examples = gather(examples_by_parent, ids)
                with torch.no_grad():
                    probabilities = score(self.mimnet["model"], self.mimnet["fit"], examples,
                                          self.mimnet["args"], torch.device("cpu"))
                position = {s.session_id: i for i, (s, _) in enumerate(items)}
                for example, p in zip(examples, probabilities):
                    out["mimnet"][position[example.group_id]] = float(p)
        return out

    def score_latest(self, events, task: str = "web") -> dict:
        """Scores for the last 0.5/1/2 s of a live event stream."""
        events = clean_events(events)
        result = {name: {} for name in self.models}
        if len(events) < 4:
            return result
        end = events[-1, 2]
        items = []
        for window in WINDOWS_S:
            session = window_session(events, end, window, task, f"live@{window:g}")
            if session is not None:
                items.append((session, window))
        scores = self.score_items(items)
        for name in self.models:
            for (_, window), value in zip(items, scores[name]):
                if np.isfinite(value):
                    result[name][f"{window:g}"] = value
        return result

    def sliding_scores(self, events, task: str = "web", step_s: float = 0.25,
                       max_windows: int = 400) -> dict[str, dict[str, np.ndarray]]:
        """Score every window ending at step_s intervals across a recording."""
        events = clean_events(events)
        if len(events) < 4:
            return {name: {f"{w:g}": np.array([]) for w in WINDOWS_S} for name in self.models}
        ends = np.arange(events[0, 2] + 500.0, events[-1, 2] + 1e-6, step_s * 1000.0)[-max_windows:]
        items = []
        for k, end in enumerate(ends):
            for window in WINDOWS_S:
                session = window_session(events, end, window, task, f"w{k}@{window:g}")
                if session is not None:
                    items.append((session, window))
        scores = self.score_items(items)
        out = {}
        for name in self.models:
            per_window = {f"{w:g}": [] for w in WINDOWS_S}
            for (_, window), value in zip(items, scores[name]):
                if np.isfinite(value):
                    per_window[f"{window:g}"].append(value)
            out[name] = {k: np.array(v) for k, v in per_window.items()}
        return out
