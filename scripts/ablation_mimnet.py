"""MIM-Net architecture ablation: encoders, fusion and the CLS token.

Variants (x-axis): raw encoder only, engineered encoder only, gated fusion,
concatenation fusion; each with and without the CLS token (two bars).

Data: same-domain web data only - Phase-1 training sessions plus all Phase-2
sessions (labelled by folder). DELBOT is not used. The official Phase-1 test
set is not touched. Protocol: 3-fold StratifiedGroupKFold (stratified by
dataset x class; Phase-2 humans grouped by user, everything else by session),
seed 0, causal prefixes 0.5/1/2 s. Every variant sees identical folds.
Score = ROC AUC per prefix on the pooled out-of-fold predictions; the plotted
value is the mean over prefixes. Results are written per variant and the run
resumes where it stopped.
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
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from scripts.gbm_pipeline import (human_dt_pool, load_delbot_sessions, load_phase1_sessions,  # noqa: E402
                                load_phase2_sessions, stable_seed, timing_jitter)  # noqa: E402
from scripts.train_multitask_mimnet import (build_examples, frame, gather, score, session_table,
                                          set_augmentation_sessions, train_fold, with_task_aux)  # noqa: E402

VARIANTS = [(fusion, cls) for fusion in ("raw", "engineered", "gated", "concat") for cls in (True, False)]
PREFIXES = (0.5, 1.0, 2.0)
# Component ablations (opt-in): name -> overrides of the training namespace.
SETTINGS = {
    "base": {},
    "t2v_none": {"time_encoding": "none"},      # no time/position encoding at all
    "t2v_index": {"time_encoding": "index"},    # event order only, no timestamps
    "noxy": {"use_position": False},            # no absolute x/y in either view
    "nocon": {"contrastive_weight": 0.0},       # no supervised contrastive loss
}


def variant_name(fusion: str, cls: bool) -> str:
    return f"{fusion}_{'cls' if cls else 'nocls'}"


def bootstrap_ci(labels, scores, groups, seed=0, resamples=500):
    """95% CI of ROC AUC, resampling groups (users/sessions)."""
    rng = np.random.default_rng(seed)
    frame_ = pd.DataFrame({"y": labels, "s": scores, "g": groups})
    unique = frame_.g.unique()
    by_group = {g: idx for g, idx in frame_.groupby("g").indices.items()}
    values = []
    for _ in range(resamples):
        pick = np.concatenate([by_group[g] for g in rng.choice(unique, len(unique))])
        y = frame_.y.values[pick]
        if y.min() != y.max():
            values.append(roc_auc_score(y, frame_.s.values[pick]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "results" / "mimnet_ablation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_folds", type=int, default=3)
    parser.add_argument("--only", nargs="*", default=None, help="variant names to run")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps_per_epoch", type=int, default=50)
    parser.add_argument("--torch_threads", type=int, default=8)
    parser.add_argument("--train_fraction", type=float, default=1.0,
                        help="Keep this fraction of training groups per (dataset, class) stratum "
                             "in every fold (min 4 groups each); test folds stay complete")
    parser.add_argument("--eval_delbot", action="store_true",
                        help="Also score every fold model on all DELBOT sessions (cross-domain test). "
                             "DELBOT examples get the web task flag, since the models never saw the circle task.")
    parser.add_argument("--variants", nargs="*", default=None,
                        help="fusion_cls names to run, e.g. gated_cls concat_cls (default: all 8)")
    parser.add_argument("--view_dropout", type=float, default=0.0, help="MIM-Net v2 modality dropout")
    parser.add_argument("--augment_timing", action="store_true", help="MIM-Net v2 jittered-bot augmentation")
    parser.add_argument("--timing_stress", action="store_true",
                        help="Also score test-fold bots after resampling their timing from training humans")
    parser.add_argument("--settings", nargs="*", default=None, choices=sorted(SETTINGS),
                        help="component ablations; each adds a _<setting> suffix (default: none = original naming)")
    cli = parser.parse_args()
    suffix = (f"_vd{int(round(cli.view_dropout * 100))}" if cli.view_dropout > 0 else "") +              ("_jit" if cli.augment_timing else "")

    # Same MIM-Net hyperparameters as the main multi-task runs.
    args = argparse.Namespace(
        prefix_grid=PREFIXES, window_len=128, stride=64, batch_size=32, steps_per_epoch=cli.steps_per_epoch,
        epochs=cli.epochs, lr=3e-4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1,
        contrastive_weight=0.1, temperature=0.1, torch_threads=cli.torch_threads, normalize="session",
        screen_width=None, screen_height=None, use_aux=True, seed=cli.seed,
    )
    torch.set_num_threads(max(1, cli.torch_threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cli.out_dir.mkdir(parents=True, exist_ok=True)

    phase1 = load_phase1_sessions(PROJECT_ROOT, ["humans_and_moderate_bots", "humans_and_advanced_bots"],
                                  split="train")
    phase2, phase2_groups = load_phase2_sessions(PROJECT_ROOT)
    sessions = phase1 + phase2
    examples_by_parent = build_examples(sessions, PREFIXES, args)
    set_augmentation_sessions(sessions)
    session_by_id = {s.session_id: s for s in sessions}
    delbot_examples = []
    if cli.eval_delbot:
        delbot = load_delbot_sessions(PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz")
        delbot_by_parent = build_examples(delbot, PREFIXES, args)
        delbot_examples = with_task_aux(gather(delbot_by_parent, delbot_by_parent.keys()), "web_phase1")
        print(f"DELBOT cross-domain examples: {len(delbot_examples)}", flush=True)
    meta = session_table(sessions)
    meta = meta[meta.session_id.isin(examples_by_parent)].reset_index(drop=True)
    meta["dataset"] = np.where(meta.session_id.str.startswith("p2:"), "phase2", "phase1")
    meta["group"] = [phase2_groups.get(s, s) for s in meta.session_id]
    group_of = dict(zip(meta.session_id, meta.group))
    strata = meta.dataset + "|" + meta.label.astype(str)
    splitter = StratifiedGroupKFold(n_splits=cli.n_folds, shuffle=True, random_state=cli.seed)
    folds = [(set(meta.session_id.iloc[tr]), set(meta.session_id.iloc[te]))
             for tr, te in splitter.split(meta, strata, meta.group)]
    if cli.train_fraction < 1.0:
        rng = np.random.default_rng(cli.seed + 7)
        reduced = []
        for train_ids, test_ids in folds:
            rows = meta[meta.session_id.isin(train_ids)]
            keep = set()
            for _, stratum in rows.groupby(rows.dataset + "|" + rows.label.astype(str)):
                groups = np.array(sorted(stratum.group.unique()))
                n = min(len(groups), max(4, int(round(len(groups) * cli.train_fraction))))
                chosen = set(rng.choice(groups, n, replace=False))
                keep |= set(stratum.session_id[stratum.group.isin(chosen)])
            reduced.append((keep, test_ids))
        folds = reduced
        print(f"train_fraction {cli.train_fraction}: train sizes {[len(tr) for tr, _ in folds]}", flush=True)
    counts = meta.groupby(["dataset", "family"]).size().to_dict()
    print(f"device {device}; sessions {counts}; folds {[len(te) for _, te in folds]}", flush=True)

    runs = [(fusion, cls, setting) for fusion, cls in VARIANTS for setting in (cli.settings or [None])]
    for fusion, cls, setting in runs:
        base = variant_name(fusion, cls)
        if cli.variants and base not in cli.variants:
            continue
        name = base + suffix + (f"_{setting}" if setting else "")
        overrides = SETTINGS[setting] if setting else {}
        if cli.only and name not in cli.only:
            continue
        path = cli.out_dir / f"{name}.json"
        report = json.loads(path.read_text()) if path.is_file() else {
            "variant": name, "fusion": fusion, "use_cls": cls, "seed": cli.seed, "n_folds": cli.n_folds,
            "view_dropout": cli.view_dropout, "augment_timing": cli.augment_timing,
            "setting": setting or "base", "overrides": overrides,
            "train_fraction": cli.train_fraction,
            "train_sessions_per_fold": [len(tr) for tr, _ in folds],
            "data": "Phase-1 train + Phase-2 (web, same domain); DELBOT and Phase-1 official test unused",
            "sessions": {f"{k[0]}:{k[1]}": int(v) for k, v in counts.items()}, "folds": {}}
        for fold, (train_ids, test_ids) in enumerate(folds):
            if str(fold) in report["folds"]:
                continue
            started = time.time()
            run_args = argparse.Namespace(**{**vars(args), "fusion": fusion, "use_cls": cls,
                                             "view_dropout": cli.view_dropout,
                                             "augment_timing": cli.augment_timing, **overrides})
            fit, _, task_of = train_fold(meta, examples_by_parent, train_ids, cli.seed,
                                         cli.seed * 1000 + fold, run_args, device)
            test_examples = gather(examples_by_parent, test_ids)
            test = frame(test_examples, score(fit["model"], fit, test_examples, run_args, device), task_of)
            report["folds"][str(fold)] = {
                "predictions": test[["session_id", "label", "prefix_seconds", "p_sup"]].to_dict("list"),
                "best_epoch": fit["checkpoint"]["best_epoch"],
                "parameters": int(sum(p.numel() for p in fit["model"].parameters())),
                "seconds": round(time.time() - started, 1)}
            if cli.timing_stress:
                pool = human_dt_pool([session_by_id[i] for i in sorted(train_ids) if session_by_id[i].label == 0])
                bots = [timing_jitter(session_by_id[i], pool, stable_seed(i, cli.seed))
                        for i in sorted(test_ids) if session_by_id[i].label == 1]
                jittered = gather(build_examples(bots, PREFIXES, run_args), [b.session_id for b in bots])
                report["folds"][str(fold)]["stress_bots"] = {
                    "prefix_seconds": [float(e.prefix_seconds) for e in jittered],
                    "p_sup": [float(x) for x in score(fit["model"], fit, jittered, run_args, device)]}
            if delbot_examples:
                report["folds"][str(fold)]["delbot_p"] = [
                    float(x) for x in score(fit["model"], fit, delbot_examples, run_args, device)]
            path.write_text(json.dumps(report), encoding="utf-8")
            print(f"{name} fold {fold}: {time.time() - started:.0f}s", flush=True)

        pooled = pd.concat([pd.DataFrame(f["predictions"]) for f in report["folds"].values()], ignore_index=True)
        pooled["dataset"] = np.where(pooled.session_id.str.startswith("p2:"), "phase2", "phase1")
        pooled["group"] = pooled.session_id.map(group_of)
        per_prefix = {}
        for prefix in PREFIXES:
            rows = pooled[np.isclose(pooled.prefix_seconds, prefix)]
            cell = {"humans": int((rows.label == 0).sum()), "bots": int((rows.label == 1).sum()),
                    "roc_auc": float(roc_auc_score(rows.label, rows.p_sup)),
                    "roc_auc_95ci": bootstrap_ci(rows.label.values, rows.p_sup.values, rows.group.values)}
            for dataset in ("phase1", "phase2"):
                sub = rows[rows.dataset == dataset]
                if sub.label.nunique() == 2:
                    cell[f"{dataset}_roc_auc"] = float(roc_auc_score(sub.label, sub.p_sup))
            per_prefix[f"{prefix:g}"] = cell
        report["per_prefix"] = per_prefix
        if all("stress_bots" in f for f in report["folds"].values()):
            humans = pooled[pooled.label == 0]
            bots = pd.concat([pd.DataFrame(f["stress_bots"]) for f in report["folds"].values()], ignore_index=True)
            stress = {}
            for prefix in PREFIXES:
                h = humans[np.isclose(humans.prefix_seconds, prefix)].p_sup.values
                b = bots[np.isclose(bots.prefix_seconds, prefix)].p_sup.values
                stress[f"{prefix:g}"] = float(roc_auc_score(np.r_[np.zeros(len(h)), np.ones(len(b))], np.r_[h, b]))
            report["stress_per_prefix"] = stress
            report["stress_mean_auc"] = float(np.mean(list(stress.values())))
        report["mean_auc"] = float(np.mean([c["roc_auc"] for c in per_prefix.values()]))
        report["mean_auc_95ci"] = [float(np.mean([c["roc_auc_95ci"][i] for c in per_prefix.values()]))
                                   for i in (0, 1)]
        if delbot_examples:
            mean_p = np.mean([f["delbot_p"] for f in report["folds"].values()], axis=0)
            cross = pd.DataFrame({"session_id": [e.group_id for e in delbot_examples],
                                  "label": [int(e.label) for e in delbot_examples],
                                  "prefix_seconds": [float(e.prefix_seconds) for e in delbot_examples],
                                  "p": mean_p})
            delbot_prefix = {}
            for prefix in PREFIXES:
                rows = cross[np.isclose(cross.prefix_seconds, prefix)]
                delbot_prefix[f"{prefix:g}"] = {
                    "humans": int((rows.label == 0).sum()), "bots": int((rows.label == 1).sum()),
                    "roc_auc": float(roc_auc_score(rows.label, rows.p)),
                    "roc_auc_95ci": bootstrap_ci(rows.label.values, rows.p.values, rows.session_id.values)}
            report["delbot_per_prefix"] = delbot_prefix
            report["delbot_note"] = ("Cross-domain: models trained on web data only; DELBOT scored with the web "
                                     "task flag; probability = mean of the fold models")
            report["delbot_mean_auc"] = float(np.mean([c["roc_auc"] for c in delbot_prefix.values()]))
            report["delbot_mean_auc_95ci"] = [float(np.mean([c["roc_auc_95ci"][i] for c in delbot_prefix.values()]))
                                              for i in (0, 1)]
            print(f"== {name}: DELBOT mean AUC {report['delbot_mean_auc']:.4f}", flush=True)
        path.write_text(json.dumps(report), encoding="utf-8")
        print(f"== {name}: mean AUC {report['mean_auc']:.4f} "
              + json.dumps({p: round(c["roc_auc"], 4) for p, c in per_prefix.items()})
              + (f" | timing-stress AUC {report['stress_mean_auc']:.4f}" if "stress_mean_auc" in report else ""),
              flush=True)


if __name__ == "__main__":
    main()
