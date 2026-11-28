from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.data import Subset

from mope.calibration import binary_metrics, fit_temperature, select_two_thresholds
from mope.data import (
    PrefixDataset,
    SessionBalancedPrefixSampler,
    TrajectoryRecord,
    collate_prefix_batch,
    load_balabit_human_records,
    load_phase1_records,
    load_shen_human_records,
    split_records,
)
from mope.losses import human_prior_loss, prefix_classification_loss
from mope.model import MoPENet


PREFIXES = (0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(total_steps * 0.05)))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _loader(
    records: list[TrajectoryRecord],
    prefixes: tuple[float, ...],
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:
    dataset = PrefixDataset(records, prefixes)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_prefix_batch,
    )


def _forward(model: MoPENet, batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return model(
        batch["features"].to(device),
        batch["incoming_targets"].to(device),
        batch["elapsed_seconds"].to(device),
        padding_mask=batch["padding_mask"].to(device),
        target_mask=batch["target_mask"].to(device),
    )


@torch.no_grad()
def _collect_outputs(
    model: MoPENet,
    records: list[TrajectoryRecord],
    device: torch.device,
    batch_size: int,
) -> list[dict]:
    model.eval()
    loader = _loader(records, PREFIXES, batch_size)
    rows = []
    for batch in loader:
        outputs = _forward(model, batch, device)
        valid = ~batch["padding_mask"].to(device)
        end_indices = valid.sum(dim=1).clamp_min(1) - 1
        row_indices = torch.arange(len(end_indices), device=device)
        logits = outputs["logits"][row_indices, end_indices].cpu().numpy()
        probabilities = torch.sigmoid(torch.as_tensor(logits)).numpy()
        for index, probability in enumerate(probabilities):
            rows.append(
                {
                    "session_id": batch["session_ids"][index],
                    "source": batch["sources"][index],
                    "family": batch["families"][index],
                    "label": int(batch["labels"][index].item()),
                    "prefix_seconds": float(batch["prefix_seconds"][index].item()),
                    "logit": float(logits[index]),
                    "p_bot": float(probability),
                }
            )
    return rows


@torch.no_grad()
def _calibrate_typicality(
    model: MoPENet,
    human_records: list[TrajectoryRecord],
    device: torch.device,
    batch_size: int,
) -> None:
    if not human_records:
        raise ValueError("Typicality calibration requires held-out human trajectories")
    model.eval()
    loader = _loader(human_records, (10.0,), batch_size)
    residuals = []
    for batch in loader:
        output = _forward(model, batch, device)
        mask = batch["target_mask"] & ~batch["padding_mask"]
        residuals.append(output["raw_typicality"][mask.to(device)].cpu())
    values = torch.cat(residuals)
    model.set_typicality_calibration(values)


def _prefix_validation(rows: list[dict]) -> tuple[dict[str, dict], float]:
    by_prefix: dict[str, list[dict]] = {}
    for row in rows:
        by_prefix.setdefault(str(row["prefix_seconds"]), []).append(row)
    metrics = {}
    aucs = []
    for prefix, samples in sorted(by_prefix.items(), key=lambda item: float(item[0])):
        labels = np.asarray([sample["label"] for sample in samples])
        scores = np.asarray([sample["p_bot"] for sample in samples])
        block = binary_metrics(labels, scores)
        metrics[prefix] = block
        if block["roc_auc"] is not None:
            aucs.append(block["roc_auc"])
    return metrics, float(np.mean(aucs)) if aucs else -1.0


def _calibration_report(
    rows: list[dict],
    temperatures: dict[str, float],
    target_fpr: float,
    target_bot_miss_rate: float,
) -> dict:
    by_prefix: dict[str, list[dict]] = {}
    for row in rows:
        by_prefix.setdefault(str(row["prefix_seconds"]), []).append(row)
    report = {}
    for prefix, samples in by_prefix.items():
        temperature = temperatures[prefix]
        humans = np.asarray([
            sample["logit"] / temperature
            for sample in samples if sample["label"] == 0
        ])
        bots = np.asarray([
            sample["logit"] / temperature
            for sample in samples if sample["label"] == 1
        ])
        report[prefix] = select_two_thresholds(
            humans,
            bots,
            target_false_positive_rate=target_fpr,
            target_bot_miss_rate=target_bot_miss_rate,
        )
    return report


def _run_prior_pretraining(
    model: MoPENet,
    records: list[TrajectoryRecord],
    validation_humans: list[TrajectoryRecord],
    device: torch.device,
    args: argparse.Namespace,
) -> list[dict]:
    if args.prior_epochs == 0:
        return []
    train_humans = [record for record in records if record.label == 0]
    if not train_humans:
        raise ValueError("Motor-prior pretraining requires training human sessions")
    train_dataset = PrefixDataset(train_humans, (2.0, 5.0, 10.0))
    validation_loader = _loader(
        validation_humans, (10.0,), args.prior_batch_size
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.prior_lr, weight_decay=args.weight_decay
    )
    scheduler = _warmup_cosine_scheduler(
        optimizer,
        max(
            1,
            args.prior_epochs
            * int(np.ceil(len(train_humans) / args.prior_batch_size)),
        ),
    )
    history = []
    best_validation_nll = float("inf")
    best_state = None
    for epoch in range(1, args.prior_epochs + 1):
        model.train()
        losses = []
        rng = np.random.default_rng(args.seed + epoch)
        selected_indices = [
            int(rng.choice(train_dataset.indices_by_session[session_index]))
            for session_index in range(len(train_humans))
        ]
        rng.shuffle(selected_indices)
        train_loader = DataLoader(
            Subset(train_dataset, selected_indices),
            batch_size=args.prior_batch_size,
            collate_fn=collate_prefix_batch,
        )
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = _forward(model, batch, device)
            loss = human_prior_loss(
                outputs,
                batch["target_mask"].to(device) & ~batch["padding_mask"].to(device),
            )
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        validation_losses = []
        with torch.no_grad():
            for batch in validation_loader:
                outputs = _forward(model, batch, device)
                mask = batch["target_mask"].to(device) & ~batch["padding_mask"].to(device)
                if torch.any(mask):
                    validation_losses.append(float(outputs["nll"][mask].mean().cpu()))
        validation_nll = float(np.mean(validation_losses)) if validation_losses else float("inf")
        history.append(
            {
                "epoch": epoch,
                "training_nll": float(np.mean(losses)),
                "validation_human_nll": validation_nll,
            }
        )
        print(
            f"prior epoch {epoch}/{args.prior_epochs}: "
            f"train_nll={history[-1]['training_nll']:.5f} "
            f"validation_human_nll={validation_nll:.5f}",
            flush=True,
        )
        if validation_nll < best_validation_nll:
            best_validation_nll = validation_nll
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    _calibrate_typicality(model, validation_humans, device, args.prior_batch_size)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train causal MoPE-Net on Phase-1 trajectories")
    parser.add_argument("--data_root", type=Path, default=Path("."))
    parser.add_argument(
        "--annotation_groups",
        nargs="+",
        default=["humans_and_moderate_bots", "humans_and_advanced_bots"],
    )
    parser.add_argument("--out_dir", type=Path, default=Path("runs/mope_phase1"))
    parser.add_argument("--balabit_human_dir", type=Path, default=None)
    parser.add_argument("--shen_human_dir", type=Path, default=None)
    parser.add_argument("--shen_timestamp_unit", choices=("ms", "s", "us"), default="ms")
    parser.add_argument("--coordinate_scale_px", type=float, default=20.0)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--mixture_components", type=int, default=5)
    parser.add_argument("--texture_channels", type=int, default=32)
    parser.add_argument("--no_texture", action="store_true")
    parser.add_argument("--prior_epochs", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--freeze_prior_epochs", type=int, default=3)
    parser.add_argument("--prior_lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--prior_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--validation_fraction", type=float, default=0.15)
    parser.add_argument("--calibration_fraction", type=float, default=0.15)
    parser.add_argument("--target_fpr", type=float, default=0.01)
    parser.add_argument("--target_bot_miss_rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.prior_epochs < 0 or args.epochs < 1:
        raise ValueError("prior_epochs must be non-negative and epochs must be positive")
    if args.freeze_prior_epochs < 0:
        raise ValueError("freeze_prior_epochs must be non-negative")
    if min(args.batch_size, args.prior_batch_size, args.eval_batch_size) < 1:
        raise ValueError("batch sizes must be positive")
    _seed_everything(args.seed)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_phase1_records(
        args.data_root,
        args.annotation_groups,
        split="train",
        coordinate_scale_px=args.coordinate_scale_px,
    )
    if args.balabit_human_dir is not None:
        records.extend(load_balabit_human_records(
            args.balabit_human_dir,
            coordinate_scale_px=args.coordinate_scale_px,
        ))
    if args.shen_human_dir is not None:
        records.extend(load_shen_human_records(
            args.shen_human_dir,
            coordinate_scale_px=args.coordinate_scale_px,
            timestamp_unit=args.shen_timestamp_unit,
        ))
    train_records, validation_records, calibration_records = split_records(
        records,
        args.validation_fraction,
        args.calibration_fraction,
        args.seed,
    )
    validation_humans = [record for record in validation_records if record.label == 0]
    calibration_humans = [record for record in calibration_records if record.label == 0]
    if not validation_humans or not calibration_humans:
        raise ValueError("Validation and calibration splits need held-out human sessions")
    record_summary = {
        source: {
            "sessions": sum(record.source == source for record in records),
            "groups": len({
                record.group_id for record in records if record.source == source
            }),
            "events": sum(
                len(record.trajectory.features)
                for record in records if record.source == source
            ),
        }
        for source in sorted({record.source for record in records})
    }
    print(
        json.dumps(
            {
                "device": str(device),
                "sources": record_summary,
                "records": len(records),
                "train": len(train_records),
                "validation": len(validation_records),
                "calibration": len(calibration_records),
                "prior_human_sessions_per_epoch": sum(
                    record.label == 0 for record in train_records
                ),
            },
            indent=2,
        ),
        flush=True,
    )

    model_config = {
        "feature_dim": 9,
        "hidden_size": args.hidden_size,
        "mixture_components": args.mixture_components,
        "texture_channels": args.texture_channels,
        "use_texture": not args.no_texture,
        "coordinate_scale_px": args.coordinate_scale_px,
    }
    model = MoPENet(**model_config).to(device)
    pretraining_history = _run_prior_pretraining(
        model,
        train_records,
        validation_humans,
        device,
        args,
    )
    if args.prior_epochs == 0:
        _calibrate_typicality(
            model, validation_humans, device, args.prior_batch_size
        )

    dataset = PrefixDataset(train_records, PREFIXES)
    sampler = SessionBalancedPrefixSampler(dataset, args.batch_size, args.seed)
    train_loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_prefix_batch,
    )
    positive_weight = torch.tensor(1.0, dtype=torch.float32, device=device)

    prior_parameters = [
        *model.event_embedding.parameters(),
        *model.gru.parameters(),
        *model.mixture_head.parameters(),
        *model.time_head.parameters(),
    ]
    prior_parameter_ids = {id(parameter) for parameter in prior_parameters}
    head_parameters = [
        parameter for parameter in model.parameters()
        if id(parameter) not in prior_parameter_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": prior_parameters, "lr": args.lr * 0.1},
            {"params": head_parameters, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = _warmup_cosine_scheduler(
        optimizer,
        max(1, args.epochs * len(train_loader)),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_validation_auc = -1.0
    best_checkpoint: dict | None = None
    for epoch in range(1, args.epochs + 1):
        prior_trainable = epoch > args.freeze_prior_epochs
        for parameter in prior_parameters:
            parameter.requires_grad_(prior_trainable)
        model.train()
        epoch_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = _forward(model, batch, device)
            loss = prefix_classification_loss(
                outputs,
                batch["labels"].to(device),
                batch["padding_mask"].to(device),
                batch["prefix_seconds"].to(device),
                positive_weight=positive_weight,
            )
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.detach().cpu()))

        if prior_trainable:
            _calibrate_typicality(
                model, validation_humans, device, args.prior_batch_size
            )
        val_rows = _collect_outputs(
            model, validation_records, device, args.eval_batch_size
        )
        val_metrics, mean_auc = _prefix_validation(val_rows)
        history.append(
            {
                "epoch": epoch,
                "training_loss": float(np.mean(epoch_losses)),
                "validation_mean_prefix_auc": mean_auc,
                "validation_by_prefix": val_metrics,
                "prior_trainable": prior_trainable,
            }
        )
        print(
            f"classification epoch {epoch}/{args.epochs}: "
            f"loss={history[-1]['training_loss']:.5f} "
            f"validation_mean_prefix_auc={mean_auc:.5f}",
            flush=True,
        )
        if mean_auc > best_validation_auc:
            best_validation_auc = mean_auc
            best_checkpoint = {
                "model_state": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "model_config": model_config,
                "feature_names": [
                    "log1p_dt_s", "asinh_dx_scale", "asinh_dy_scale",
                    "log1p_speed_scale", "signed_log1p_acceleration_scale",
                    "sin_turn", "cos_turn", "clipped_curvature_scale",
                    "pause_over_80ms",
                ],
                "typicality": {
                    "mean": float(model.typicality_mean.cpu()),
                    "std": float(model.typicality_std.cpu()),
                    "entropy_approximation": "moment-matched Gaussian entropy",
                },
                "splits": {
                    "train_session_ids": [record.session_id for record in train_records],
                    "validation_session_ids": [
                        record.session_id for record in validation_records
                    ],
                    "calibration_session_ids": [
                        record.session_id for record in calibration_records
                    ],
                },
                "validation": val_metrics,
                "args": vars(args),
                "data_summary": record_summary,
                "parameter_count": model.parameter_count(),
            }

    if best_checkpoint is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    model.load_state_dict(best_checkpoint["model_state"])
    calibration_rows = _collect_outputs(
        model, calibration_records, device, args.eval_batch_size
    )
    temperatures = {}
    rows_by_prefix: dict[str, list[dict]] = {}
    for row in calibration_rows:
        rows_by_prefix.setdefault(str(row["prefix_seconds"]), []).append(row)
    for prefix, rows in rows_by_prefix.items():
        temperatures[prefix] = fit_temperature(
            np.asarray([row["logit"] for row in rows]),
            np.asarray([row["label"] for row in rows]),
        )
    best_checkpoint["calibration"] = {
        "temperatures": temperatures,
        "two_thresholds": _calibration_report(
            calibration_rows,
            temperatures,
            args.target_fpr,
            args.target_bot_miss_rate,
        ),
        "note": "FPR thresholds are withheld when the calibration human count cannot support the requested tail probability.",
    }
    best_checkpoint["pretraining_history"] = pretraining_history
    best_checkpoint["history"] = history
    torch.save(best_checkpoint, args.out_dir / "best_model.pt")
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "device": str(device),
                "records": len(records),
                "train": len(train_records),
                "validation": len(validation_records),
                "calibration": len(calibration_records),
                "parameters": model.parameter_count(),
                "best_validation_mean_prefix_auc": best_validation_auc,
                "checkpoint": str(args.out_dir / "best_model.pt"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
