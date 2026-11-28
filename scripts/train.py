"""
train.py

Trains the Track A Transformer classifier on labeled human/bot mouse
sessions.

USAGE
-----
    python scripts/train.py --human_dir runs/staged_phase1_moderate/train/human --bot_dir runs/staged_phase1_moderate/train/bot --out_dir runs/exp1

Key design decisions (see inline comments for why):
  - train/val split happens at the SESSION level, before windowing, so
    windows from the same session never appear in both splits (that would
    leak information and make val metrics optimistic).
  - feature normalization (z-score) is fit on the TRAIN sessions only and
    then applied to val -- fitting on everything would leak val statistics
    into training.
  - class-weighted loss (pos_weight in BCEWithLogitsLoss) compensates for
    human/bot sessions being imbalanced, which is typical for datasets like
    DELBOT-Mouse.
  - metrics are reported at both the WINDOW level (what the model directly
    optimizes) and the SESSION level (mean predicted probability across a
    session's windows) -- session level is what you actually care about in
    deployment, and won't be the same as window-level.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dataset import MouseWindowDataset, compute_feature_stats
from dataset.db_gan_loader import load_db_gan_sessions
from model.model import TrajectoryTransformer
from preprocessing.track_a_features import AUX_NAMES, FEATURE_NAMES, load_labeled_sessions


def session_level_split(sessions, val_frac: float, seed: int):
    """Split at the SESSION level (not window level) so no session's windows
    leak across train/val. Stratified by label to keep class balance similar
    in both splits."""
    rng = np.random.default_rng(seed)
    by_label: dict[int, dict[str, list]] = {}
    for s in sessions:
        parts = s.session_id.split("/")
        group_id = (
            parts[1]
            if len(parts) >= 3 and parts[0] in {"balabit", "shen"}
            else s.session_id
        )
        by_label.setdefault(s.label, {}).setdefault(group_id, []).append(s)

    train, val = [], []
    for groups in by_label.values():
        group_ids = list(groups)
        rng.shuffle(group_ids)
        n_val = max(1, int(round(len(group_ids) * val_frac))) if len(group_ids) > 1 else 0
        val_groups = set(group_ids[:n_val])
        for group_id, group_sessions in groups.items():
            (val if group_id in val_groups else train).extend(group_sessions)
    return train, val


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    window_probs, window_labels, session_idxs = [], [], []
    for batch in loader:
        features = batch["features"].to(device)
        dt_cum = batch["dt_cum"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        aux = batch["aux"].to(device)
        logits = model(features, dt_cum, padding_mask, aux)
        probs = torch.sigmoid(logits).cpu().numpy()
        window_probs.append(probs)
        window_labels.append(batch["label"].numpy())
        session_idxs.append(batch["session_idx"].numpy())
    window_probs = np.concatenate(window_probs)
    window_labels = np.concatenate(window_labels)
    session_idxs = np.concatenate(session_idxs)

    window_preds = (window_probs >= 0.5).astype(int)
    metrics = {
        "window_f1": f1_score(window_labels, window_preds, zero_division=0),
    }
    if len(np.unique(window_labels)) > 1:
        metrics["window_auc"] = roc_auc_score(window_labels, window_probs)

    # aggregate to session level: mean predicted probability across a
    # session's windows, then threshold -- this is the number that matters
    # in deployment, since you classify a SESSION, not an isolated window.
    session_prob, session_label = {}, {}
    for p, l, sidx in zip(window_probs, window_labels, session_idxs):
        session_prob.setdefault(sidx, []).append(p)
        session_label[sidx] = l
    sess_ids = sorted(session_prob)
    sess_probs = np.array([np.mean(session_prob[i]) for i in sess_ids])
    sess_labels = np.array([session_label[i] for i in sess_ids])
    sess_preds = (sess_probs >= 0.5).astype(int)
    metrics["session_f1"] = f1_score(sess_labels, sess_preds, zero_division=0)
    if len(np.unique(sess_labels)) > 1:
        metrics["session_auc"] = roc_auc_score(sess_labels, sess_probs)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Train Track A mouse trajectory Transformer")
    ap.add_argument("--human_dir", required=True)
    ap.add_argument("--bot_dir", required=True)
    ap.add_argument("--synthetic_bot_dir", default=None,
                    help="Optional root folder for BeCAPTCHA DB_GAN; expected to contain raw/ and neuromotor/ subfolders.")
    ap.add_argument("--out_dir", default="runs/default")
    ap.add_argument("--window_len", type=int, default=128)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--dim_feedforward", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalize", choices=["viewport", "session", "none"], default="session")
    ap.add_argument("--screen_width", type=float, default=None)
    ap.add_argument("--screen_height", type=float, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading sessions (normalize='{args.normalize}') ...")
    sessions = load_labeled_sessions(
        args.human_dir, args.bot_dir, normalize=args.normalize,
        screen_width=args.screen_width, screen_height=args.screen_height,
    )
    if args.synthetic_bot_dir is not None:
        synthetic_root = Path(args.synthetic_bot_dir)
        synthetic_sessions = load_db_gan_sessions(
            synthetic_root / "raw",
            synthetic_root / "neuromotor",
            label=1,
            normalize=args.normalize,
            screen_width=args.screen_width,
            screen_height=args.screen_height,
        )
        sessions.extend(synthetic_sessions)
        print(f"  Added {len(synthetic_sessions)} synthetic DB_GAN bot sessions")

    n_human = sum(1 for s in sessions if s.label == 0)
    n_bot = sum(1 for s in sessions if s.label == 1)
    print(f"  {len(sessions)} sessions loaded ({n_human} human, {n_bot} bot)")
    if n_human == 0 or n_bot == 0:
        raise SystemExit("Need at least one session of each class.")

    train_sessions, val_sessions = session_level_split(sessions, args.val_frac, args.seed)
    print(f"  train: {len(train_sessions)} sessions, val: {len(val_sessions)} sessions")

    stats = compute_feature_stats(train_sessions)

    train_ds = MouseWindowDataset(train_sessions, stats, args.window_len, args.stride)
    val_ds = MouseWindowDataset(val_sessions, stats, args.window_len, args.window_len)  # non-overlapping for eval
    print(f"  train windows: {len(train_ds)}, val windows: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    n_train_human_windows = sum(1 for i in range(len(train_ds)) if train_sessions[train_ds.items[i][0]].label == 0)
    n_train_bot_windows = len(train_ds) - n_train_human_windows
    pos_weight = torch.tensor([n_train_human_windows / max(n_train_bot_windows, 1)], device=device)
    print(f"  class balance (train windows): human={n_train_human_windows} bot={n_train_bot_windows} "
          f"-> pos_weight={pos_weight.item():.3f}")

    model = TrajectoryTransformer(
        n_features=len(FEATURE_NAMES), aux_dim=len(AUX_NAMES),
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward, dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            features = batch["features"].to(device)
            dt_cum = batch["dt_cum"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            aux = batch["aux"].to(device)
            labels = batch["label"].to(device)

            logits = model(features, dt_cum, padding_mask, aux)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        train_loss = total_loss / max(n_batches, 1)
        val_metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)
        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  " +
              "  ".join(f"{k}={v:.4f}" for k, v in val_metrics.items()))

        val_auc = val_metrics.get("session_auc", val_metrics.get("window_auc", val_metrics["window_f1"]))
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                "model_state": model.state_dict(),
                "feature_stats": {"mean": stats.mean, "std": stats.std,
                                   "aux_mean": stats.aux_mean, "aux_std": stats.aux_std},
                "args": vars(args),
            }, out_dir / "best_model.pt")

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nBest checkpoint saved to {out_dir / 'best_model.pt'}")
    print(f"Training history saved to {out_dir / 'history.json'}")


if __name__ == "__main__":
    main()
