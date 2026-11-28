from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dataset import (
    MouseWindowDataset,
    compute_feature_stats,
    compute_raw_coordinate_stats,
)
from dataset.balabit_loader import load_balabit_sessions
from dataset.db_gan_loader import load_db_gan_sessions
from dataset.shenstatic_loader import load_shen_sessions, split_shen_sessions_by_user
from model.mim_net import MIMNet, mimnet_loss
from preprocessing.track_a_features import AUX_NAMES, FEATURE_NAMES, load_labeled_sessions
from scripts.train import session_level_split
from scripts.gbm_pipeline import load_phase1_sessions
from model.gbm_model import PREFIX_GRID_S
from preprocessing.track_a_features import build_prefix_session


class SessionBalancedBatchSampler(Sampler[list[int]]):
    """Sample multiple sessions per class so SupCon has cross-session positives."""

    def __init__(
        self,
        dataset: MouseWindowDataset,
        batch_size: int,
        seed: int,
        max_batches: int = 0,
        strata_of_session: list | None = None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        # Optional per-session stratum (e.g. task). When given, each class
        # draws a stratum uniformly before drawing a group, so a large task
        # cannot swamp a small one.
        self.strata_of_group: dict[int, object] = {}
        # label -> original-session group -> member session (prefix) -> window items.
        # Sampling picks original sessions, then a member uniformly, then a
        # window, so long prefixes (many windows) do not dominate short ones.
        self.indices_by_class: dict[int, dict[int, dict[int, list[int]]]] = {0: {}, 1: {}}
        group_of_session = getattr(dataset, "group_of_session", None)
        for item_index, (session_index, _) in enumerate(dataset.items):
            label = dataset.sessions[session_index].label
            group = (
                group_of_session[session_index] if group_of_session is not None
                else session_index
            )
            (
                self.indices_by_class[label]
                .setdefault(group, {})
                .setdefault(session_index, [])
                .append(item_index)
            )
            if strata_of_session is not None:
                self.strata_of_group[group] = strata_of_session[session_index]
        if not self.indices_by_class[0] or not self.indices_by_class[1]:
            raise ValueError("Session-balanced batches require both classes")
        # label -> stratum -> group ids
        self.groups_by_stratum: dict[int, dict[object, np.ndarray]] = {}
        if strata_of_session is not None:
            for label, groups in self.indices_by_class.items():
                by_stratum: dict[object, list[int]] = {}
                for group in groups:
                    by_stratum.setdefault(self.strata_of_group[group], []).append(group)
                self.groups_by_stratum[label] = {
                    key: np.array(value) for key, value in sorted(by_stratum.items(), key=lambda kv: str(kv[0]))
                }

        self.sessions_per_class = max(2, batch_size // 8)
        self.windows_per_session = max(1, batch_size // (2 * self.sessions_per_class))
        self.effective_batch_size = 2 * self.sessions_per_class * self.windows_per_session
        estimated_batches = max(1, math.ceil(len(dataset) / self.effective_batch_size))
        self.num_batches = min(estimated_batches, max_batches) if max_batches > 0 else estimated_batches

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.num_batches):
            batch: list[int] = []
            for label in (0, 1):
                groups = self.indices_by_class[label]
                strata = self.groups_by_stratum.get(label)
                if strata and len(strata) > 1:
                    keys = list(strata)
                    selected = [
                        rng.choice(strata[keys[int(rng.integers(len(keys)))]])
                        for _ in range(self.sessions_per_class)
                    ]
                else:
                    group_ids = np.array(list(groups))
                    selected = rng.choice(
                        group_ids,
                        size=self.sessions_per_class,
                        replace=len(group_ids) < self.sessions_per_class,
                    )
                for group_id in selected:
                    members = list(groups[int(group_id)].values())
                    for _ in range(self.windows_per_session):
                        choices = members[int(rng.integers(len(members)))]
                        batch.append(int(choices[int(rng.integers(len(choices)))]))
            rng.shuffle(batch)
            yield batch


@torch.no_grad()
def collect_session_outputs(model, loader, device):
    model.eval()
    session_probabilities: dict[int, list[float]] = {}
    session_embeddings: dict[int, list[np.ndarray]] = {}
    session_labels: dict[int, int] = {}
    for batch in loader:
        result = model(
            batch["raw"].to(device),
            batch["features"].to(device),
            batch["dt_cum"].to(device),
            batch["padding_mask"].to(device),
            batch["aux"].to(device),
        )
        probabilities = torch.sigmoid(result["logits"]).cpu().numpy()
        embeddings = result["embedding"].cpu().numpy()
        for probability, embedding, label, session_index in zip(
            probabilities,
            embeddings,
            batch["label"].numpy().astype(int),
            batch["session_idx"].numpy().astype(int),
        ):
            session_probabilities.setdefault(session_index, []).append(float(probability))
            session_embeddings.setdefault(session_index, []).append(embedding)
            session_labels[session_index] = int(label)

    session_ids = sorted(session_probabilities)
    probabilities = np.array([
        np.mean(session_probabilities[session_id]) for session_id in session_ids
    ])
    embeddings = np.stack([
        np.mean(session_embeddings[session_id], axis=0) for session_id in session_ids
    ])
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    labels = np.array([session_labels[session_id] for session_id in session_ids])
    return probabilities, embeddings, labels


def choose_balanced_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))
    return max(
        candidates,
        key=lambda threshold: (
            balanced_accuracy_score(labels, scores >= threshold),
            -abs(float(threshold) - 0.5),
        ),
    ).item()


def calculate_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predictions = scores >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(predictions == labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "pr_auc": float(average_precision_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
    }


def split_proxy_positive_sessions(
    sessions: list,
    test_fraction: float,
    seed: int,
) -> tuple[list, list]:
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("synthetic bot test fraction must be between 0 and 1")
    if len(sessions) < 2:
        raise ValueError("At least two DB_GAN sessions are required for a held-out split")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(sessions))
    test_count = min(len(sessions) - 1, max(1, int(round(len(sessions) * test_fraction))))
    test_indices = set(indices[:test_count].tolist())
    train_sessions = [session for index, session in enumerate(sessions) if index not in test_indices]
    test_sessions = [session for index, session in enumerate(sessions) if index in test_indices]
    return train_sessions, test_sessions


def expand_prefix_sessions(base_sessions, prefix_grid, args) -> list:
    """Turn original sessions into causal prefix examples (one per eligible prefix)."""
    out = []
    for session in base_sessions:
        raw = {
            "session_id": session.session_id,
            "x": session.x,
            "y": session.y,
            "t": session.t_seconds * 1000.0,
        }
        for prefix_seconds in prefix_grid:
            data = build_prefix_session(
                raw,
                label=session.label,
                prefix_seconds=prefix_seconds,
                normalize=args.normalize,
                screen_width=args.screen_width,
                screen_height=args.screen_height,
            )
            if data is not None:
                out.append(data)
    if not out:
        raise ValueError("No sessions produced any eligible prefix examples")
    return out


def per_prefix_auc(sessions, scores, targets) -> dict:
    """Validation ROC-AUC per prefix duration (scores are in session order)."""
    result = {}
    prefixes = np.array([
        s.prefix_seconds if s.prefix_seconds is not None else -1.0 for s in sessions
    ])
    for prefix in sorted(set(prefixes.tolist())):
        mask = prefixes == prefix
        if prefix < 0 or len(np.unique(targets[mask])) < 2:
            continue
        result[f"{prefix:g}"] = float(roc_auc_score(targets[mask], scores[mask]))
    return result


def fit_novelty_model(train_embeddings: np.ndarray, train_labels: np.ndarray) -> dict:
    means, variances = {}, {}
    for label in (0, 1):
        class_embeddings = train_embeddings[train_labels == label]
        means[str(label)] = class_embeddings.mean(axis=0)
        variances[str(label)] = np.maximum(class_embeddings.var(axis=0), 1e-4)
    return {"means": means, "variances": variances}


def novelty_scores(embeddings: np.ndarray, novelty_model: dict) -> np.ndarray:
    distances = []
    for label in (0, 1):
        mean = novelty_model["means"][str(label)]
        variance = novelty_model["variances"][str(label)]
        distances.append(np.sqrt(np.mean((embeddings - mean) ** 2 / variance, axis=1)))
    return np.minimum(distances[0], distances[1])


def fit_mimnet(
    train_sessions,
    val_sessions,
    args,
    device,
    *,
    aux_dim: int = 2,
    strata_of_session: list | None = None,
    per_prefix_validation: bool = False,
    log=print,
) -> dict:
    """Train MIM-Net; select the epoch by (validation AUC, -validation log-loss).

    Returns the model with the best weights loaded, the fitted normalization
    stats, the validation loader, the history and a checkpoint dict holding
    model_state, model_config, feature_stats, raw_stats, validation_threshold.
    """
    feature_stats = compute_feature_stats(train_sessions)
    raw_stats = compute_raw_coordinate_stats(train_sessions)
    train_dataset = MouseWindowDataset(
        train_sessions, feature_stats, args.window_len, args.stride, raw_stats,
    )
    val_dataset = MouseWindowDataset(
        val_sessions, feature_stats, args.window_len, args.window_len, raw_stats,
    )
    sampler = SessionBalancedBatchSampler(
        train_dataset, args.batch_size, args.seed, max_batches=args.steps_per_epoch,
        strata_of_session=strata_of_session,
    )
    log(
        f"Training windows={len(train_dataset)}; batches/epoch={len(sampler)} "
        f"(cap={args.steps_per_epoch or 'none'})"
    )
    train_loader = DataLoader(train_dataset, batch_sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    train_labels = np.array([session.label for session in train_sessions])
    if set(train_labels.tolist()) != {0, 1}:
        raise ValueError("Both classes must appear in the training split")
    positive_weight = torch.tensor(
        [(train_labels == 0).sum() / max((train_labels == 1).sum(), 1)],
        dtype=torch.float32,
        device=device,
    )

    model_config = {
        "engineered_dim": len(FEATURE_NAMES),
        "aux_dim": aux_dim,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "use_aux": args.use_aux,
        "fusion": getattr(args, "fusion", "gated"),
        "use_cls": getattr(args, "use_cls", True),
        "view_dropout": getattr(args, "view_dropout", 0.0),
    }
    # Opt-in ablation switches; only written when changed so old configs stay identical.
    if getattr(args, "time_encoding", "time2vec") != "time2vec":
        model_config["time_encoding"] = args.time_encoding
    if not getattr(args, "use_position", True):
        model_config["use_position"] = False
        model_config["engineered_position_indices"] = tuple(
            FEATURE_NAMES.index(name) for name in ("x_norm", "y_norm"))
    model = MIMNet(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_key = (-1.0, -float("inf"))
    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        log(f"Starting epoch {epoch}/{args.epochs} ({len(train_loader)} batches)")
        model.train()
        total_loss = total_bce = total_contrastive = 0.0
        batches = 0
        for batch in train_loader:
            raw = batch["raw"].to(device)
            features = batch["features"].to(device)
            dt_cum = batch["dt_cum"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            aux = batch["aux"].to(device)
            labels = batch["label"].to(device)
            session_ids = batch["group_idx"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(raw, features, dt_cum, padding_mask, aux)
            losses = mimnet_loss(
                outputs,
                labels,
                session_ids,
                positive_weight=positive_weight,
                contrastive_weight=args.contrastive_weight,
                temperature=args.temperature,
            )
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(losses["loss"].detach())
            total_bce += float(losses["classification"].detach())
            total_contrastive += float(losses["contrastive"].detach())
            batches += 1
            if batches % 25 == 0:
                log(f"  completed {batches}/{len(train_loader)} batches")

        val_scores, _, val_targets = collect_session_outputs(model, val_loader, device)
        val_metrics = calculate_metrics(val_targets, val_scores, 0.5)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(batches, 1),
            "train_bce": total_bce / max(batches, 1),
            "train_contrastive": total_contrastive / max(batches, 1),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        if per_prefix_validation:
            if len(val_scores) != len(val_sessions):
                raise RuntimeError("Every validation prefix must produce at least one window")
            row["val_roc_auc_by_prefix"] = per_prefix_auc(val_sessions, val_scores, val_targets)
        history.append(row)
        log(
            f"epoch {epoch:3d} loss={row['train_loss']:.4f} "
            f"bce={row['train_bce']:.4f} con={row['train_contrastive']:.4f} "
            f"val_auc={val_metrics['roc_auc']:.4f} val_bacc={val_metrics['balanced_accuracy']:.4f}"
        )

        val_auc = val_metrics["roc_auc"] if val_metrics["roc_auc"] is not None else -1.0
        clipped = np.clip(val_scores, 1e-7, 1 - 1e-7)
        val_logloss = float(-np.mean(
            val_targets * np.log(clipped) + (1 - val_targets) * np.log(1 - clipped)
        ))
        row["val_logloss"] = val_logloss
        # AUC saturates at 1.0 on small in-domain validation sets; break ties
        # with validation log-loss so selection keeps improving calibration.
        selection_key = (val_auc, -val_logloss)
        if selection_key > best_key:
            best_key = selection_key
            best = {
                "model_state": copy.deepcopy(model.state_dict()),
                "validation_threshold": choose_balanced_threshold(val_targets, val_scores),
                "best_epoch": epoch,
            }

    model.load_state_dict(best["model_state"])
    checkpoint = {
        "model_state": best["model_state"],
        "model_config": model_config,
        "feature_stats": {
            "mean": feature_stats.mean,
            "std": feature_stats.std,
            "aux_mean": feature_stats.aux_mean,
            "aux_std": feature_stats.aux_std,
        },
        "raw_stats": {"mean": raw_stats.mean, "std": raw_stats.std},
        "validation_threshold": best["validation_threshold"],
        "best_epoch": best["best_epoch"],
    }
    return {
        "model": model,
        "feature_stats": feature_stats,
        "raw_stats": raw_stats,
        "val_loader": val_loader,
        "history": history,
        "checkpoint": checkpoint,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the full MIM-Net model on a labeled session dataset")
    parser.add_argument("--human_dir", default=None, help="Directory of human JSON sessions")
    parser.add_argument("--bot_dir", default=None, help="Directory of bot JSON sessions")
    parser.add_argument(
        "--balabit_human_dir",
        default=None,
        help="Balabit human-only session directory, normally data/Balabit/training_files",
    )
    parser.add_argument(
        "--shen_human_dir",
        default=None,
        help="ShenStatic human trajectory root, normally data/shenstatic/shen-static/data",
    )
    parser.add_argument(
        "--shen_test_fraction",
        type=float,
        default=0.2,
        help="Fraction of ShenStatic user groups reserved for human-only evaluation",
    )
    parser.add_argument(
        "--synthetic_bot_dir",
        default=None,
        help="Optional DB_GAN root with raw/ and neuromotor/; these are proxy-positive labels",
    )
    parser.add_argument(
        "--synthetic_bot_test_fraction",
        type=float,
        default=0.2,
        help="DB_GAN session fraction reserved for an untouched proxy-positive evaluation split",
    )
    parser.add_argument("--out_dir", default="runs/mimnet_moderate_bots")
    parser.add_argument("--window_len", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=50,
        help="Maximum session-balanced batches per epoch; use 0 to traverse the full window set",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dim_feedforward", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--contrastive_weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--torch_threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--normalize", choices=["viewport", "session", "none"], default="session")
    parser.add_argument("--screen_width", type=float, default=None)
    parser.add_argument("--screen_height", type=float, default=None)
    parser.add_argument("--use_aux", action=argparse.BooleanOptionalAction, default=True,
                        help="Use auxiliary summary features; set --no-use_aux to test shortcut exposure.")
    parser.add_argument("--data_root", default=None,
                        help="Repository root holding phase1/ (used with --annotation_groups)")
    parser.add_argument("--annotation_groups", nargs="+", default=None,
                        help="Phase-1 annotation groups; loads their official TRAIN split")
    parser.add_argument("--prefix_training", action="store_true",
                        help=("Split original sessions, then train/validate on causal "
                              "time prefixes built only from events inside each prefix"))
    parser.add_argument("--prefix_grid", type=float, nargs="+", default=list(PREFIX_GRID_S))
    parser.add_argument("--eval_human_dir", default=None)
    parser.add_argument("--eval_bot_dir", default=None)
    args = parser.parse_args()

    if args.steps_per_epoch < 0:
        raise ValueError("--steps_per_epoch must be non-negative")
    torch.set_num_threads(max(1, args.torch_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix_grid = tuple(sorted(set(float(prefix) for prefix in args.prefix_grid)))
    if args.prefix_training:
        if not args.annotation_groups or args.data_root is None:
            raise ValueError("--prefix_training requires --data_root and --annotation_groups")
        if any((args.human_dir, args.bot_dir, args.balabit_human_dir,
                args.shen_human_dir, args.synthetic_bot_dir)):
            raise ValueError(
                "--prefix_training currently supports only Phase-1 annotation groups"
            )
        base_sessions = load_phase1_sessions(args.data_root, args.annotation_groups, split="train")
        # Split ORIGINAL sessions before expanding into prefixes, so every
        # prefix of a session lands on one side of the split.
        train_base, val_base = session_level_split(base_sessions, args.val_frac, args.seed)
        if {s.session_id for s in train_base} & {s.session_id for s in val_base}:
            raise RuntimeError("Original sessions leaked between train and validation")
        train_sessions = expand_prefix_sessions(train_base, prefix_grid, args)
        val_sessions = expand_prefix_sessions(val_base, prefix_grid, args)
        synthetic_test_sessions = []
        shen_test_sessions = []
        print(
            f"Phase-1 train sessions: {len(base_sessions)} original "
            f"(train={len(train_base)}, val={len(val_base)}); prefix examples "
            f"train={len(train_sessions)}, val={len(val_sessions)} at {prefix_grid}s"
        )
    else:
        if (args.human_dir is None) != (args.bot_dir is None):
            raise ValueError("--human_dir and --bot_dir must be provided together")
        if not any((args.human_dir, args.balabit_human_dir, args.shen_human_dir, args.synthetic_bot_dir)):
            raise ValueError("Provide JSON training directories, a human dataset directory, and/or --synthetic_bot_dir")

        sessions = []
        synthetic_test_sessions = []
        print("Loading training trajectories...", flush=True)
        if args.human_dir is not None and args.bot_dir is not None:
            sessions.extend(load_labeled_sessions(
                args.human_dir,
                args.bot_dir,
                normalize=args.normalize,
                screen_width=args.screen_width,
                screen_height=args.screen_height,
            ))
        if args.balabit_human_dir is not None:
            balabit_sessions = load_balabit_sessions(
                args.balabit_human_dir,
                label=0,
                normalize=args.normalize,
                screen_width=args.screen_width,
                screen_height=args.screen_height,
            )
            sessions.extend(balabit_sessions)
            print(f"Loaded {len(balabit_sessions)} Balabit human sessions")
        if args.shen_human_dir is not None:
            shen_sessions = load_shen_sessions(
                args.shen_human_dir,
                label=0,
                normalize=args.normalize,
                screen_width=args.screen_width,
                screen_height=args.screen_height,
            )
            shen_sessions, shen_test_sessions = split_shen_sessions_by_user(
                shen_sessions,
                args.shen_test_fraction,
                args.seed,
            )
            sessions.extend(shen_sessions)
            print(
                f"Loaded {len(shen_sessions)} ShenStatic training/validation sessions; "
                f"reserved {len(shen_test_sessions)} sessions from "
                f"{len({session.session_id.split('/')[1] for session in shen_test_sessions})} users"
            )
        else:
            shen_test_sessions = []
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
            synthetic_sessions, synthetic_test_sessions = split_proxy_positive_sessions(
                synthetic_sessions,
                args.synthetic_bot_test_fraction,
                args.seed,
            )
            sessions.extend(synthetic_sessions)
            print(
                f"Loaded {len(synthetic_sessions)} DB_GAN training/validation sessions and "
                f"reserved {len(synthetic_test_sessions)} held-out proxy-positive sessions"
            )
        train_sessions, val_sessions = session_level_split(sessions, args.val_frac, args.seed)
    if not train_sessions or not val_sessions:
        raise ValueError("Training and validation splits must both contain sessions")
    print(f"Training examples: train={len(train_sessions)}, val={len(val_sessions)}")

    fit = fit_mimnet(
        train_sessions, val_sessions, args, device,
        per_prefix_validation=args.prefix_training,
    )
    model, feature_stats, raw_stats = fit["model"], fit["feature_stats"], fit["raw_stats"]
    val_loader, history = fit["val_loader"], fit["history"]
    best_checkpoint = {
        **fit["checkpoint"],
        "aux_names": AUX_NAMES[:2],
        "args": vars(args),
        "split": {
            "train_session_ids": [s.session_id for s in train_sessions],
            "validation_session_ids": [s.session_id for s in val_sessions],
            "synthetic_test_session_ids": [
                s.session_id for s in synthetic_test_sessions
            ],
            "shen_test_session_ids": [s.session_id for s in shen_test_sessions],
            # Original (parent) session IDs; prefix examples share these.
            "train_parent_session_ids": sorted({s.group_id for s in train_sessions}),
            "validation_parent_session_ids": sorted({s.group_id for s in val_sessions}),
        },
        "prefix_training": bool(args.prefix_training),
        "prefix_grid_seconds": list(prefix_grid) if args.prefix_training else None,
    }
    train_loader_eval = DataLoader(
        MouseWindowDataset(train_sessions, feature_stats, args.window_len, args.window_len, raw_stats),
        batch_size=args.batch_size,
        shuffle=False,
    )
    _, train_embeddings, train_targets = collect_session_outputs(model, train_loader_eval, device)
    novelty_model = fit_novelty_model(train_embeddings, train_targets)
    val_embeddings = collect_session_outputs(model, val_loader, device)[1]
    val_novelty = novelty_scores(val_embeddings, novelty_model)
    best_checkpoint["novelty_model"] = novelty_model
    best_checkpoint["novelty_threshold"] = float(np.quantile(val_novelty, 0.95))
    torch.save(best_checkpoint, out_dir / "best_model.pt")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {out_dir / 'best_model.pt'}")
    print(f"Saved training history to {out_dir / 'history.json'}")
    print(f"Validation-selected threshold: {best_checkpoint['validation_threshold']:.6f}")
    print(f"Validation-calibrated novelty threshold: {best_checkpoint['novelty_threshold']:.6f}")

    if args.eval_human_dir and args.eval_bot_dir:
        eval_sessions = load_labeled_sessions(
            args.eval_human_dir,
            args.eval_bot_dir,
            normalize=args.normalize,
            screen_width=args.screen_width,
            screen_height=args.screen_height,
        )
        if not eval_sessions:
            raise ValueError("Evaluation dataset is empty")
        eval_feature_stats = compute_feature_stats(train_sessions)
        eval_raw_stats = compute_raw_coordinate_stats(train_sessions)
        eval_dataset = MouseWindowDataset(
            eval_sessions,
            eval_feature_stats,
            args.window_len,
            args.window_len,
            eval_raw_stats,
        )
        eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
        eval_scores, _, eval_targets = collect_session_outputs(model, eval_loader, device)
        eval_threshold = choose_balanced_threshold(eval_targets, eval_scores)
        eval_metrics = calculate_metrics(eval_targets, eval_scores, eval_threshold)
        print("cross_dataset_eval_metrics")
        print(json.dumps(eval_metrics, indent=2))


if __name__ == "__main__":
    main()
