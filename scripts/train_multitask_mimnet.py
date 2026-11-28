"""Multi-task MIM-Net: Phase-1 web + DELBOT circle sessions, task flag in aux.

Same protocol as scripts/train_multitask_gbm.py, on the same folds (same seed):
leave-one-bot-generator-out and leave-one-human-source-out over DELBOT, with
every Phase-1 training session always in training. Each fold holds out 15% of
its training sessions (stratified by task and label, session-disjoint) for
checkpoint selection and for the 5%-FPR operating threshold on DELBOT humans.

Optional --timing_stress re-scores each fold's held-out bots after replacing
their inter-event timing with intervals drawn from training-fold humans.

Writes a per-seed JSON with the same shape as the GBM report, so
scripts/aggregate_multitask_gbm.py aggregates it unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset import MouseWindowDataset
from scripts.gbm_pipeline import (
    human_dt_pool,
    load_delbot_sessions,
    load_phase1_sessions,
    make_feature_table,
    stable_seed,
    timing_jitter,
)
from scripts.train_mimnet import collect_session_outputs, expand_prefix_sessions, fit_mimnet
from scripts.train_multitask_gbm import (
    HUMAN_FPR_TARGET,
    MINIMUM_CLASS_SESSIONS,
    add_task_column,
    generator_holdout_folds,
    session_meta,
    human_source_holdout_folds,
    prefix_metrics,
    task_of_source,
)
from model.gbm_model import PREFIX_GRID_S, TASK_CODES

SCHEMA = "mimnet_task"
AUX_DIM = 3  # [log1p_displacement, full_efficiency, task_code]


def with_task_aux(examples: list, task: str) -> list:
    """Replace each example's aux with [aux0, aux1, task_code] (in place)."""
    code = float(TASK_CODES[task])
    for example in examples:
        example.aux = np.array([example.aux[0], example.aux[1], code], dtype=np.float32)
    return examples


def build_examples(sessions, prefix_grid, args) -> dict[str, list]:
    """parent session id -> its causal prefix examples (task flag in aux)."""
    out = {}
    for session in sessions:
        try:
            examples = expand_prefix_sessions([session], prefix_grid, args)
        except ValueError:
            continue  # session too short for every prefix in the grid
        out[session.session_id] = with_task_aux(examples, task_of_source(session.source))
    return out


def session_table(sessions) -> pd.DataFrame:
    meta = pd.DataFrame({
        "session_id": [s.session_id for s in sessions],
        "label": [s.label for s in sessions],
        "family": [s.family for s in sessions],
        "source": [s.source for s in sessions],
    })
    meta["task"] = meta["source"].map(task_of_source)
    return meta


def inner_split(meta: pd.DataFrame, ids: set, seed: int) -> tuple[list, list]:
    rows = meta[meta.session_id.isin(ids)]
    strata = rows["task"] + "|" + rows["label"].astype(str)
    train, valid = train_test_split(
        rows["session_id"].tolist(), test_size=0.15, random_state=seed, stratify=strata,
    )
    return sorted(train), sorted(valid)


def gather(examples_by_parent: dict, ids) -> list:
    return [e for i in sorted(ids) if i in examples_by_parent for e in examples_by_parent[i]]


def score(model, fit, examples, args, device) -> np.ndarray:
    dataset = MouseWindowDataset(
        examples, fit["feature_stats"], args.window_len, args.window_len, fit["raw_stats"],
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    probabilities, _, _ = collect_session_outputs(model, loader, device)
    if len(probabilities) != len(examples):
        raise RuntimeError("Every prefix example must produce at least one window")
    return probabilities


def frame(examples, probabilities, meta_by_id) -> pd.DataFrame:
    return pd.DataFrame({
        "session_id": [e.group_id for e in examples],
        "label": [int(e.label) for e in examples],
        "prefix_seconds": [float(e.prefix_seconds) for e in examples],
        "task": [meta_by_id[e.group_id] for e in examples],
        "p_sup": probabilities,
    })


_AUGMENT_SESSIONS: dict = {}


def set_augmentation_sessions(sessions) -> None:
    """Register the raw sessions that --augment_timing may jitter (keyed by session_id)."""
    _AUGMENT_SESSIONS.clear()
    _AUGMENT_SESSIONS.update({s.session_id: s for s in sessions})


def timing_augmented_examples(inner_train, task_of, fold_seed, args, probability=0.5) -> list:
    """Jittered copies of training bots: path kept, inter-event intervals resampled
    from training humans of the same task. Copies keep the parent session_id, so
    they share its group and can never leak into another fold."""
    sessions = [_AUGMENT_SESSIONS[i] for i in inner_train if i in _AUGMENT_SESSIONS]
    pools = {}
    for task in {task_of[s.session_id] for s in sessions}:
        humans = [s for s in sessions if s.label == 0 and task_of[s.session_id] == task]
        if humans:
            pools[task] = human_dt_pool(humans)
    rng = np.random.default_rng(fold_seed + 17)
    jittered = [timing_jitter(s, pools[task_of[s.session_id]], stable_seed(s.session_id, fold_seed))
                for s in sessions
                if s.label == 1 and task_of[s.session_id] in pools and rng.random() < probability]
    by_parent = build_examples(jittered, args.prefix_grid, args)
    return gather(by_parent, by_parent.keys())


def train_fold(meta, examples_by_parent, train_ids, seed, fold_seed, args, device):
    inner_train, inner_valid = inner_split(meta, train_ids, seed)
    train_examples = gather(examples_by_parent, inner_train)
    valid_examples = gather(examples_by_parent, inner_valid)
    task_of = dict(zip(meta.session_id, meta.task))
    if getattr(args, "augment_timing", False):
        if not _AUGMENT_SESSIONS:
            raise RuntimeError("--augment_timing needs set_augmentation_sessions() first")
        train_examples = train_examples + timing_augmented_examples(inner_train, task_of, fold_seed, args)
    strata = [task_of[e.group_id] for e in train_examples]
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed % (2**32))
    fit_args = argparse.Namespace(**{**vars(args), "seed": fold_seed})
    fit = fit_mimnet(
        train_examples, valid_examples, fit_args, device,
        aux_dim=AUX_DIM, strata_of_session=strata, log=lambda *_: None,
    )
    valid = frame(valid_examples, score(fit["model"], fit, valid_examples, args, device), task_of)
    valid_humans = valid[(valid.label == 0) & (valid.task == "circle_delbot")]
    threshold = (float(np.quantile(valid_humans.p_sup, 1 - HUMAN_FPR_TARGET))
                 if len(valid_humans) else np.inf)
    return fit, threshold, task_of


def run_holdout(meta, examples_by_parent, delbot_by_id, folds, seed, args, device,
                timing_stress: bool, label: str):
    phase1_ids = set(meta.session_id[meta.task == "web_phase1"])
    scored, stressed = [], []
    for fold, (train_ids, test_ids) in enumerate(folds):
        started = time.time()
        fit, threshold, task_of = train_fold(
            meta, examples_by_parent, set(train_ids) | phase1_ids, seed,
            seed * 1000 + fold, args, device,
        )
        test_examples = gather(examples_by_parent, test_ids)
        test = frame(test_examples, score(fit["model"], fit, test_examples, args, device), task_of)
        test["thr_sup"] = threshold
        scored.append(test)
        if timing_stress:
            pool = human_dt_pool([delbot_by_id[i] for i in sorted(train_ids)
                                  if delbot_by_id[i].label == 0])
            bot_ids = sorted(i for i in test_ids if delbot_by_id[i].label == 1)
            jittered = build_examples(
                [timing_jitter(delbot_by_id[i], pool, stable_seed(i, seed)) for i in bot_ids],
                args.prefix_grid, args,
            )
            bot_examples = gather(jittered, bot_ids)
            bots = frame(bot_examples, score(fit["model"], fit, bot_examples, args, device), task_of)
            stressed.append(pd.concat([test[test.label == 0], bots], ignore_index=True))
        print(f"  [{label}] fold {fold + 1}/{len(folds)} done in {time.time() - started:.0f}s "
              f"(best epoch {fit['checkpoint']['best_epoch']})", flush=True)
    return (pd.concat(scored, ignore_index=True),
            pd.concat(stressed, ignore_index=True) if stressed else None)


def _aucs(metrics: dict) -> str:
    return json.dumps({p: round(m["roc_auc"], 3) for p, m in metrics.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--annotation_groups", nargs="+",
                        default=["humans_and_moderate_bots", "humans_and_advanced_bots"])
    parser.add_argument("--archive", type=Path,
                        default=PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--min_source_humans", type=int, default=MINIMUM_CLASS_SESSIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timing_stress", action="store_true")
    parser.add_argument("--only_generators", nargs="*", default=None,
                        help="Restrict generator holdouts (smoke tests)")
    parser.add_argument("--skip_source_holdout", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    # MIM-Net hyperparameters: same defaults as scripts/train_mimnet.py prefix runs.
    parser.add_argument("--prefix_grid", type=float, nargs="+", default=list(PREFIX_GRID_S))
    parser.add_argument("--window_len", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--steps_per_epoch", type=int, default=50)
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
    parser.add_argument("--normalize", choices=["viewport", "session", "none"], default="session")
    parser.add_argument("--screen_width", type=float, default=None)
    parser.add_argument("--screen_height", type=float, default=None)
    parser.add_argument("--use_aux", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--view_dropout", type=float, default=0.0,
                        help="MIM-Net v2: modality dropout probability (training only)")
    parser.add_argument("--augment_timing", action="store_true",
                        help="MIM-Net v2: add jittered-timing copies of training bots")
    args = parser.parse_args()
    args.prefix_grid = tuple(sorted(set(float(p) for p in args.prefix_grid)))

    torch.set_num_threads(max(1, args.torch_threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    phase1 = load_phase1_sessions(args.data_root, args.annotation_groups, split="train")
    delbot = load_delbot_sessions(args.archive)
    delbot_by_id = {s.session_id: s for s in delbot}
    meta_all = session_table(phase1 + delbot)
    if meta_all.session_id.duplicated().any():
        raise ValueError("Phase-1 and DELBOT session IDs collide")
    examples_by_parent = build_examples(phase1 + delbot, args.prefix_grid, args)
    set_augmentation_sessions(phase1 + delbot)
    meta = meta_all[meta_all.session_id.isin(examples_by_parent)].reset_index(drop=True)
    # Fold table built by the GBM's own code path (same rows, same order), so
    # StratifiedKFold yields the identical folds for the same seed. Sessions
    # with no MIM-Net prefix example are simply absent from gather().
    delbot_meta = session_meta(add_task_column(make_feature_table(delbot)))
    missing = set(delbot_meta.session_id) - set(examples_by_parent)
    print(f"DELBOT sessions in GBM fold table without a MIM-Net prefix example: {len(missing)}",
          flush=True)
    generators = sorted(set(delbot_meta.loc[delbot_meta.label == 1, "family"]))
    if args.only_generators is not None:
        generators = [g for g in generators if g in set(args.only_generators)]
    human_counts = Counter(delbot_meta.loc[delbot_meta.label == 0, "source"])
    sources = sorted(s for s, n in human_counts.items() if n >= args.min_source_humans)
    print(f"Prefix examples built for {len(examples_by_parent)} sessions; "
          f"generators={generators}; sources={sources}", flush=True)

    report = {
        "seed": args.seed,
        "n_folds": args.n_folds,
        "model": "MIM-Net, multi-task (task flag in aux), causal prefixes",
        "note": (
            "Same folds as scripts/train_multitask_gbm.py for the same seed. "
            "Operating thresholds come from inner-validation DELBOT humans "
            "(5% FPR target), never from test. DELBOT is a synthetic circle task."
        ),
        "delbot_sessions": {
            "humans_by_source": dict(sorted(human_counts.items())),
            "bots_by_generator": dict(sorted(
                Counter(delbot_meta.loc[delbot_meta.label == 1, "family"]).items())),
        },
        "generator_holdout": {},
        "source_holdout": {},
    }
    for generator in generators:
        folds = generator_holdout_folds(delbot_meta, generator, args.n_folds, args.seed)
        scored, stressed = run_holdout(meta, examples_by_parent, delbot_by_id, folds, args.seed,
                                       args, device, args.timing_stress, f"gen:{generator}")
        entry = {"supervised": prefix_metrics(scored, "p_sup", args.seed, "thr_sup")}
        if stressed is not None:
            entry["supervised_timing_stress"] = prefix_metrics(stressed, "p_sup", args.seed)
        report["generator_holdout"].setdefault(SCHEMA, {})[generator] = entry
        print(f"[{SCHEMA}] held-out generator {generator}: {_aucs(entry['supervised'])}"
              + (f" stress {_aucs(entry['supervised_timing_stress'])}" if stressed is not None else ""),
              flush=True)
    for source in ([] if args.skip_source_holdout else sources):
        folds = human_source_holdout_folds(delbot_meta, source, args.n_folds, args.seed)
        scored, _ = run_holdout(meta, examples_by_parent, delbot_by_id, folds, args.seed,
                                args, device, False, f"src:{source}")
        entry = {"supervised": prefix_metrics(scored, "p_sup", args.seed, "thr_sup")}
        report["source_holdout"].setdefault(SCHEMA, {})[source] = entry
        print(f"[{SCHEMA}] held-out human source {source}: {_aucs(entry['supervised'])}", flush=True)

    # Final model: Phase-1 train + all DELBOT; scored only on official Phase-1 test.
    fit, threshold, _ = train_fold(meta, examples_by_parent, set(meta.session_id), args.seed,
                                   args.seed * 1000 + 999, args, device)
    phase1_test = load_phase1_sessions(args.data_root, args.annotation_groups, split="test")
    if {s.session_id for s in phase1_test} & {s.session_id for s in phase1}:
        raise ValueError("Official Phase-1 test sessions overlap Phase-1 training sessions")
    test_examples_by_parent = build_examples(phase1_test, args.prefix_grid, args)
    test_examples = gather(test_examples_by_parent, test_examples_by_parent)
    test_meta = {s.session_id: "web_phase1" for s in phase1_test}
    test = frame(test_examples, score(fit["model"], fit, test_examples, args, device), test_meta)
    report["final_model_phase1_official_test"] = prefix_metrics(test, "p_sup", args.seed)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        **fit["checkpoint"],
        "aux_names": ["log1p_displacement", "full_efficiency", "task_code"],
        "task_codes": TASK_CODES,
        "delbot_human_threshold_5pct_fpr": threshold,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "prefix_training": True,
        "prefix_grid_seconds": list(args.prefix_grid),
        "training_parent_session_ids": sorted(meta.session_id),
    }, args.model_dir / "best_model.pt")
    (args.model_dir / "history.json").write_text(json.dumps(fit["history"], indent=2),
                                                  encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {args.out} and final model to {args.model_dir}")


if __name__ == "__main__":
    main()
