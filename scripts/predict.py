"""
predict.py

Load a checkpoint from train.py and classify new (unlabeled) session JSON
files, aggregating window-level predictions to one P(bot) per session (mean
probability across that session's windows -- same aggregation used for the
session-level metrics during training).

USAGE
    python predict.py --checkpoint runs/exp1/best_model.pt --session_dir new_sessions/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dataset import FeatureStats
from model.model import TrajectoryTransformer
from preprocessing.track_a_features import AUX_NAMES, FEATURE_NAMES, build_track_a_features
from features.trajectory_features import clean_session, parse_session_file


def make_window_batches(features: np.ndarray, dt_raw: np.ndarray, aux: np.ndarray, stats: FeatureStats, window_len: int):
    T = features.shape[0]
    starts = list(range(0, max(T - window_len, 0) + 1, window_len)) or [0]
    feats, dts, masks = [], [], []
    for start in starts:
        end = min(start + window_len, T)
        f = stats.apply(features[start:end])
        d = dt_raw[start:end]
        L = f.shape[0]
        pad = window_len - L
        if pad > 0:
            f = np.pad(f, ((0, pad), (0, 0)))
            d = np.pad(d, (0, pad))
        mask = np.zeros(window_len, dtype=bool)
        if pad > 0:
            mask[L:] = True
        feats.append(f)
        dts.append(np.cumsum(d))
        masks.append(mask)
    aux_norm = np.tile(stats.apply_aux(aux), (len(feats), 1))
    return (
        torch.from_numpy(np.stack(feats)).float(),
        torch.from_numpy(np.stack(dts)).float(),
        torch.from_numpy(np.stack(masks)),
        torch.from_numpy(aux_norm).float(),
    )


def main():
    ap = argparse.ArgumentParser(description="Classify mouse sessions as human/bot using a trained checkpoint")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--session_dir", required=True, help="Directory of session JSON files to classify")
    ap.add_argument("--out", default=None, help="Optional path to save predictions as JSON")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, weights_only=False)
    cfg = ckpt["args"]
    stats = FeatureStats(
        mean=ckpt["feature_stats"]["mean"], std=ckpt["feature_stats"]["std"],
        aux_mean=ckpt["feature_stats"]["aux_mean"], aux_std=ckpt["feature_stats"]["aux_std"],
    )
    model = TrajectoryTransformer(
        n_features=len(FEATURE_NAMES), aux_dim=len(AUX_NAMES),
        d_model=cfg["d_model"], nhead=cfg["nhead"], num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    results = {}
    for p in sorted(Path(args.session_dir).glob("*.json")):
        session = clean_session(parse_session_file(p))
        sd = build_track_a_features(
            session, label=0, normalize=cfg["normalize"],
            screen_width=cfg.get("screen_width"), screen_height=cfg.get("screen_height"),
        )
        if sd is None:
            print(f"  [skip] {p.name}: too few points")
            continue
        feats, dts, masks, aux = make_window_batches(sd.features, sd.dt_raw, sd.aux, stats, cfg["window_len"])
        with torch.no_grad():
            probs = torch.sigmoid(model(feats, dts, masks, aux)).numpy()
        session_prob = float(np.mean(probs))
        label = "bot" if session_prob >= 0.5 else "human"
        results[sd.session_id] = {"p_bot": session_prob, "predicted_label": label, "n_windows": len(probs)}
        print(f"{sd.session_id:30s}  P(bot)={session_prob:.4f}  -> {label}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved predictions to {args.out}")


if __name__ == "__main__":
    main()
