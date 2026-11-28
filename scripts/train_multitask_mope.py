"""MoPE-Net v2: multi-task, task-conditioned, two-sided-typicality evaluation.

Same protocol as scripts/train_multitask_gbm.py / train_multitask_mimnet.py:
leave-one-generator-out on DELBOT with the GBM's folds (same seed, same
sessions), Phase-1 training data always in training, causal prefixes
0.5/1/2/5 s, threshold = 95th percentile of inner-validation DELBOT humans.

MoPE-specific choices:
  * Task ids: DELBOT = 1 (circle task); Phase-1, Balabit, ShenStatic = 0.
  * The human-only motor prior is pretrained once per fold on that fold's
    training humans (Phase-1 + DELBOT train humans + Balabit + a ShenStatic
    subsample). Training humans do not depend on which generator is held
    out, so one prior serves all four generators of a fold.
  * The classifier (all MoPE parameters, prior at 0.1x lr after a freeze) is
    then trained per (generator, fold) on Phase-1 train + DELBOT train sessions.
  * Fold-0 ablations: --variant no_two_sided / no_texture.
  * Prior ablations: --variant no_pretrain / no_prior (no pretraining, no typicality,
    all parameters at the full learning rate, no freeze).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from torch.nn.utils import clip_grad_norm_  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from scripts.gbm_pipeline import load_delbot_sessions, make_feature_table  # noqa: E402
from scripts.train_multitask_gbm import (add_task_column, generator_holdout_folds, prefix_metrics,  # noqa: E402
                                       session_meta)
from mope.data import (PrefixDataset, SessionBalancedPrefixSampler, collate_prefix_batch,  # noqa: E402
                       load_balabit_human_records, load_delbot_records, load_phase1_records,
                       load_shen_human_records)
from mope.losses import human_prior_loss, prefix_classification_loss  # noqa: E402
from mope.model import MoPENet  # noqa: E402
from mope.train import _warmup_cosine_scheduler  # noqa: E402

PREFIXES = (0.5, 1.0, 2.0, 5.0)
PRIOR_PREFIXES = (2.0, 5.0, 10.0)
PRIOR_PREFIX_NAMES = ("event_embedding.", "task_embedding.", "gru.", "mixture_head.", "time_head.")
VARIANTS = {
    "v2": {"task_count": 2, "two_sided_typicality": True, "use_texture": True},
    "no_two_sided": {"task_count": 2, "two_sided_typicality": False, "use_texture": True},
    "no_texture": {"task_count": 2, "two_sided_typicality": True, "use_texture": False},
    # Is the human motor prior needed? GRU kept as a plain supervised encoder (no human-only
    # pretraining, no typicality) vs no GRU at all (texture CNN + evidence accumulator).
    "no_pretrain": {"task_count": 2, "use_texture": True, "use_typicality": False},
    "no_prior": {"task_count": 2, "use_texture": True, "use_typicality": False, "use_gru": False},
}
USES_PRIOR = {name for name, cfg in VARIANTS.items() if cfg.get("use_typicality", True)}


def task_of_record(record) -> int:
    return 1 if record.source.startswith("delbot") else 0


def task_ids(batch) -> torch.Tensor:
    return torch.tensor([1 if s.startswith("delbot") else 0 for s in batch["sources"]], dtype=torch.long)


def forward(model, batch, device):
    return model(batch["features"].to(device), batch["incoming_targets"].to(device),
                 batch["elapsed_seconds"].to(device), padding_mask=batch["padding_mask"].to(device),
                 target_mask=batch["target_mask"].to(device), task_ids=task_ids(batch).to(device))


@torch.no_grad()
def calibrate_typicality(model, humans, device, batch_size):
    model.eval()
    loader = DataLoader(PrefixDataset(humans, (10.0,)), batch_size=batch_size, collate_fn=collate_prefix_batch)
    residuals = []
    for batch in loader:
        out = forward(model, batch, device)
        mask = (batch["target_mask"] & ~batch["padding_mask"]).to(device)
        residuals.append(out["raw_typicality"][mask].cpu())
    model.set_typicality_calibration(torch.cat(residuals))


@torch.no_grad()
def score_records(model, records, device, batch_size, prefixes=PREFIXES) -> pd.DataFrame:
    """Final-event probability per (session, prefix); sessions shorter than a prefix are skipped
    (same rule as the GBM / MIM-Net evaluations)."""
    model.eval()
    long_enough = {r.session_id: float(r.trajectory.elapsed_seconds[-1]) for r in records}
    loader = DataLoader(PrefixDataset(records, prefixes), batch_size=batch_size, collate_fn=collate_prefix_batch)
    rows = []
    for batch in loader:
        out = forward(model, batch, device)
        valid = ~batch["padding_mask"].to(device)
        end = valid.sum(dim=1).clamp_min(1) - 1
        logits = out["logits"][torch.arange(len(end), device=device), end].cpu()
        for i, p in enumerate(torch.sigmoid(logits).numpy()):
            prefix = float(batch["prefix_seconds"][i])
            sid = batch["session_ids"][i]
            if long_enough[sid] >= prefix:
                rows.append({"session_id": sid, "label": int(batch["labels"][i]), "prefix_seconds": prefix,
                             "task": "circle_delbot" if batch["sources"][i].startswith("delbot") else "web_phase1",
                             "family": batch["families"][i], "p_sup": float(p)})
    return pd.DataFrame(rows)


def pretrain_prior(humans, args, device, log):
    torch.manual_seed(args.seed)
    model = MoPENet(**VARIANTS["v2"]).to(device)
    train, val = [], []
    rng = np.random.default_rng(args.seed)
    groups = sorted({h.group_id for h in humans})
    val_groups = set(rng.choice(groups, max(2, int(round(len(groups) * 0.1))), replace=False))
    for h in humans:
        (val if h.group_id in val_groups else train).append(h)
    dataset = PrefixDataset(train, PRIOR_PREFIXES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.prior_lr, weight_decay=1e-4)
    steps = args.prior_epochs * int(np.ceil(len(train) / args.prior_batch_size))
    scheduler = _warmup_cosine_scheduler(optimizer, max(1, steps))
    best, best_state = float("inf"), None
    for epoch in range(1, args.prior_epochs + 1):
        model.train()
        picks = [int(rng.choice(dataset.indices_by_session[i])) for i in range(len(train))]
        rng.shuffle(picks)
        for batch in DataLoader(Subset(dataset, picks), batch_size=args.prior_batch_size,
                                collate_fn=collate_prefix_batch):
            optimizer.zero_grad(set_to_none=True)
            out = forward(model, batch, device)
            loss = human_prior_loss(out, (batch["target_mask"] & ~batch["padding_mask"]).to(device))
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        model.eval()
        with torch.no_grad():
            losses = []
            for batch in DataLoader(PrefixDataset(val, (10.0,)), batch_size=args.prior_batch_size,
                                    collate_fn=collate_prefix_batch):
                mask = (batch["target_mask"] & ~batch["padding_mask"]).to(device)
                losses.append(float(forward(model, batch, device)["nll"][mask].mean()))
        val_nll = float(np.mean(losses))
        log(f"    prior epoch {epoch}: val_human_nll={val_nll:.4f}")
        if val_nll < best:
            best = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                          if k.startswith(PRIOR_PREFIX_NAMES)}
    return best_state, best


def train_classifier(prior_state, train_records, variant, args, device, log):
    """Inner 15% validation split (task x label stratified) for selection, typicality and threshold."""
    torch.manual_seed(args.seed)
    strata = [f"{task_of_record(r)}|{r.label}" for r in train_records]
    inner, valid = train_test_split(train_records, test_size=0.15, random_state=args.seed, stratify=strata)
    model = MoPENet(**VARIANTS[variant]).to(device)
    if prior_state is not None:
        missing, unexpected = model.load_state_dict(prior_state, strict=False)
        if unexpected or any(k.startswith(PRIOR_PREFIX_NAMES) for k in missing):
            raise RuntimeError("prior state does not match the model's prior parameters")
    valid_humans = [r for r in valid if r.label == 0]
    if model.use_typicality:
        calibrate_typicality(model, valid_humans, device, args.eval_batch_size)
    dataset = PrefixDataset(inner, PREFIXES)
    loader = DataLoader(dataset, batch_sampler=SessionBalancedPrefixSampler(dataset, args.batch_size, args.seed),
                        collate_fn=collate_prefix_batch)
    prior_params = ([p for n, p in model.named_parameters() if n.startswith(PRIOR_PREFIX_NAMES)]
                    if prior_state is not None else [])
    prior_ids = {id(p) for p in prior_params}
    optimizer = torch.optim.AdamW([{"params": prior_params, "lr": args.lr * 0.1},
                                   {"params": [p for p in model.parameters() if id(p) not in prior_ids],
                                    "lr": args.lr}], weight_decay=1e-4)
    scheduler = _warmup_cosine_scheduler(optimizer, max(1, args.epochs * len(loader)))
    best_auc, best_state = -1.0, None
    from sklearn.metrics import roc_auc_score
    for epoch in range(1, args.epochs + 1):
        trainable = epoch > args.freeze_prior_epochs
        for p in prior_params:
            p.requires_grad_(trainable)
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            out = forward(model, batch, device)
            loss = prefix_classification_loss(out, batch["labels"].to(device), batch["padding_mask"].to(device),
                                              batch["prefix_seconds"].to(device))
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        if trainable and model.use_typicality:
            calibrate_typicality(model, valid_humans, device, args.eval_batch_size)
        scored = score_records(model, valid, device, args.eval_batch_size)
        aucs = [roc_auc_score(g.label, g.p_sup) for _, g in scored.groupby("prefix_seconds") if g.label.nunique() == 2]
        mean_auc = float(np.mean(aucs))
        log(f"    epoch {epoch}: val mean prefix AUC {mean_auc:.4f}")
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    scored = score_records(model, valid, device, args.eval_batch_size)
    delbot_humans = scored[(scored.label == 0) & (scored.task == "circle_delbot")]
    threshold = float(np.quantile(delbot_humans.p_sup, 0.95)) if len(delbot_humans) else np.inf
    return model, threshold, best_auc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="subset of folds (ablations)")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="v2")
    parser.add_argument("--only_generators", nargs="*", default=None)
    parser.add_argument("--skip_final", action="store_true")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "multitask_mope" / "seed_0.json")
    parser.add_argument("--model_dir", type=Path, default=PROJECT_ROOT / "runs" / "multitask_mope_seed_0")
    parser.add_argument("--shen_max_sessions", type=int, default=1000)
    parser.add_argument("--prior_epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--freeze_prior_epochs", type=int, default=2)
    parser.add_argument("--prior_lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--prior_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda m: print(m, flush=True)
    started = time.time()

    phase1 = load_phase1_records(PROJECT_ROOT, ["humans_and_moderate_bots", "humans_and_advanced_bots"], "train")
    delbot = load_delbot_records(PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz")
    balabit = load_balabit_human_records(PROJECT_ROOT / "data" / "Balabit" / "training_files")
    shen = load_shen_human_records(PROJECT_ROOT / "data" / "shenstatic" / "shen-static" / "data")
    rng = np.random.default_rng(args.seed)
    if len(shen) > args.shen_max_sessions:
        shen = [shen[i] for i in sorted(rng.choice(len(shen), args.shen_max_sessions, replace=False))]
    delbot_by_id = {r.session_id: r for r in delbot}
    delbot_meta = session_meta(add_task_column(make_feature_table(
        load_delbot_sessions(PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz"))))
    unknown = set(delbot_meta.session_id) - set(delbot_by_id)
    if unknown:
        raise ValueError(f"{len(unknown)} GBM fold sessions have no MoPE record, e.g. {sorted(unknown)[:3]}")
    generators = sorted(set(delbot_meta.loc[delbot_meta.label == 1, "family"]))
    if args.only_generators:
        generators = [g for g in generators if g in args.only_generators]
    folds_by_gen = {g: generator_holdout_folds(delbot_meta, g, args.n_folds, args.seed) for g in generators}
    fold_ids = args.folds if args.folds is not None else list(range(args.n_folds))
    log(f"device {device}; variant {args.variant}; phase1 {len(phase1)}, delbot {len(delbot)}, "
        f"balabit {len(balabit)}, shen {len(shen)}; generators {generators}; folds {fold_ids}")

    report = {"seed": args.seed, "n_folds": args.n_folds, "variant": args.variant,
              "model": f"MoPE-Net v2 ({args.variant}): task-conditioned, multi-task, causal prefixes",
              "config": VARIANTS[args.variant], "folds_run": fold_ids,
              "note": __doc__.strip(), "generator_holdout": {"mope_task": {}}}
    scored_by_gen = {g: [] for g in generators}
    priors = {}
    for fold in fold_ids:
        any_train = folds_by_gen[generators[0]][fold][0]
        humans = ([r for r in phase1 if r.label == 0] + balabit + shen
                  + [delbot_by_id[i] for i in sorted(any_train) if delbot_by_id[i].label == 0])
        if args.variant in USES_PRIOR:
            log(f"fold {fold}: prior on {len(humans)} human sessions")
            priors[fold], _ = pretrain_prior(humans, args, device, log)
        else:
            priors[fold] = None
        for generator in generators:
            t0 = time.time()
            train_ids, test_ids = folds_by_gen[generator][fold]
            train_records = phase1 + [delbot_by_id[i] for i in sorted(train_ids)]
            model, threshold, val_auc = train_classifier(priors[fold], train_records, args.variant, args, device,
                                                         lambda *_: None)
            test = score_records(model, [delbot_by_id[i] for i in sorted(test_ids)], device, args.eval_batch_size)
            test["thr_sup"] = threshold
            scored_by_gen[generator].append(test)
            log(f"  gen {generator} fold {fold}: val AUC {val_auc:.3f}, test rows {len(test)}, "
                f"{time.time() - t0:.0f}s")
        for generator in generators:
            scored = pd.concat(scored_by_gen[generator], ignore_index=True)
            report["generator_holdout"]["mope_task"][generator] = {
                "supervised": prefix_metrics(scored, "p_sup", args.seed, "thr_sup")}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for generator, entry in report["generator_holdout"]["mope_task"].items():
        log(f"held-out {generator}: " + json.dumps({p: round(m["roc_auc"], 3) for p, m in entry["supervised"].items()}))

    if not args.skip_final:
        humans = [r for r in phase1 if r.label == 0] + balabit + shen + [r for r in delbot if r.label == 0]
        log("final model: prior on all humans, classifier on Phase-1 train + all DELBOT")
        prior = pretrain_prior(humans, args, device, log)[0] if args.variant in USES_PRIOR else None
        model, threshold, _ = train_classifier(prior, phase1 + delbot, args.variant, args, device, log)
        phase1_test = load_phase1_records(PROJECT_ROOT, ["humans_and_moderate_bots", "humans_and_advanced_bots"],
                                          "test")
        test = score_records(model, phase1_test, device, args.eval_batch_size)
        report["final_model_phase1_official_test"] = prefix_metrics(test, "p_sup", args.seed)
        args.model_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": model.state_dict(), "model_config": VARIANTS[args.variant],
                    "delbot_human_threshold_5pct_fpr": threshold, "args": {k: str(v) for k, v in vars(args).items()}},
                   args.model_dir / "best_model.pt")
        log("Phase-1 test: " + json.dumps({p: round(m["roc_auc"], 3)
                                           for p, m in report["final_model_phase1_official_test"].items()}))
    report["seconds"] = round(time.time() - started)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"saved {args.out}")


if __name__ == "__main__":
    main()
