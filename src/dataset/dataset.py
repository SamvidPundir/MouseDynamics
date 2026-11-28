"""
dataset.py

Turns a list of track_a_features.SessionData into fixed-length windows for
the Transformer. Sessions are thousands of points long and vary in length --
feeding a whole session at once would make attention cost (O(seq_len^2))
explode and would need heavy padding to batch sessions of very different
lengths together. Chunking into fixed windows also multiplies the number of
training examples, which matters when labeled sessions are scarce.

Windows inherit their parent session's label. At inference time, aggregate
window-level predictions back to a session-level decision (mean probability
or majority vote) -- see aggregate_predictions() in train.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing.track_a_features import SessionData


@dataclass
class FeatureStats:
    mean: np.ndarray      # (n_features,)
    std: np.ndarray       # (n_features,)
    aux_mean: np.ndarray  # (n_aux,)
    aux_std: np.ndarray   # (n_aux,)

    def apply(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) / self.std

    def apply_aux(self, aux: np.ndarray) -> np.ndarray:
        return (aux - self.aux_mean) / self.aux_std


@dataclass
class RawCoordinateStats:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, raw_xy: np.ndarray) -> np.ndarray:
        return (raw_xy - self.mean) / self.std


def compute_feature_stats(sessions: list[SessionData]) -> FeatureStats:
    """
    Fit z-score mean/std on the given sessions ONLY (call this on the TRAIN
    split, then apply the same stats to val/test -- fitting on all data would
    leak test-set information into the normalization).
    """
    all_feats = np.concatenate([s.features for s in sessions], axis=0)
    mean = all_feats.mean(axis=0)
    std = all_feats.std(axis=0)
    std[std < 1e-8] = 1.0

    all_aux = np.stack([s.aux for s in sessions], axis=0)
    aux_mean = all_aux.mean(axis=0)
    aux_std = all_aux.std(axis=0)
    aux_std[aux_std < 1e-8] = 1.0

    return FeatureStats(mean=mean, std=std, aux_mean=aux_mean, aux_std=aux_std)


def compute_raw_coordinate_stats(sessions: list[SessionData]) -> RawCoordinateStats:
    all_xy = np.concatenate([session.raw_xy for session in sessions], axis=0)
    mean = all_xy.mean(axis=0)
    std = all_xy.std(axis=0)
    std[std < 1e-8] = 1.0
    return RawCoordinateStats(mean=mean, std=std)


class MouseWindowDataset(Dataset):
    def __init__(
        self,
        sessions: list[SessionData],
        stats: FeatureStats,
        window_len: int = 128,
        stride: int = 64,
        raw_stats: RawCoordinateStats | None = None,
    ):
        self.window_len = window_len
        self.sessions = sessions
        self.stats = stats
        self.raw_stats = raw_stats
        self.items: list[tuple[int, int]] = []  # (session_index, window_start)
        # Prefix examples cut from one original session share a group index;
        # SupCon and batch balancing must treat them as the same session.
        group_index: dict[str, int] = {}
        self.group_of_session = [
            group_index.setdefault(getattr(s, "group_id", s.session_id), len(group_index))
            for s in sessions
        ]
        for s_idx, s in enumerate(sessions):
            T = s.features.shape[0]
            if T == 0:
                continue
            if T <= window_len:
                self.items.append((s_idx, 0))
            else:
                starts = list(range(0, T - window_len + 1, stride))
                if starts[-1] != T - window_len:
                    starts.append(T - window_len)
                self.items.extend((s_idx, st) for st in starts)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        s_idx, start = self.items[idx]
        s = self.sessions[s_idx]
        T = s.features.shape[0]
        end = min(start + self.window_len, T)

        feat = self.stats.apply(s.features[start:end])          # (L, F)
        raw_xy = s.raw_xy[start:end]
        if self.raw_stats is not None:
            raw_xy = self.raw_stats.apply(raw_xy)
        dt = s.dt_raw[start:end]                                  # (L,)
        aux = self.stats.apply_aux(s.aux)                         # (A,)

        L = feat.shape[0]
        pad_len = self.window_len - L
        if pad_len > 0:
            feat = np.pad(feat, ((0, pad_len), (0, 0)))
            raw_xy = np.pad(raw_xy, ((0, pad_len), (0, 0)))
            dt = np.pad(dt, (0, pad_len))
        padding_mask = np.zeros(self.window_len, dtype=bool)
        if pad_len > 0:
            padding_mask[L:] = True

        dt_cum = np.cumsum(dt)  # elapsed time since window start, for Time2Vec
        relative_time = dt_cum - dt_cum[0]
        raw = np.concatenate([raw_xy, relative_time[:, None]], axis=1)

        return {
            "features": torch.from_numpy(feat).float(),
            "raw": torch.from_numpy(raw).float(),
            "dt_cum": torch.from_numpy(dt_cum).float(),
            "padding_mask": torch.from_numpy(padding_mask),
            "aux": torch.from_numpy(aux).float(),
            "label": torch.tensor(float(s.label)),
            "session_idx": s_idx,
            "group_idx": self.group_of_session[s_idx],
        }
