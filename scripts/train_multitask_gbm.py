"""Task-covered (multi-task) GBM with generator- and human-source-holdout evaluation.

Why: a GBM trained only on Phase-1 web data is systematically inverted on
DELBOT circle drawing (ROC-AUC ~0.2-0.3), while the same features separate
DELBOT in-task at ~0.98. The fix is task coverage: train on every task with
in-task humans AND in-task bots, give the task as a categorical feature, and
judge the model only on bot generators / human sources it never saw.

Protocols (all session-disjoint; Phase-1 official TRAIN sessions are always
in training, Phase-1 official TEST is never used except by the final model):

  generator_holdout  For each DELBOT bot generator G: K folds over DELBOT
                     sessions; train on Phase-1 + DELBOT outside the fold
                     minus every G session; test on fold humans + fold G bots.
                     Every human and every G bot is scored exactly once.
  source_holdout     Same, holding out one DELBOT human recording source
                     (device/setup) instead of a generator, to expose
                     device leakage.
  anomaly            Human-only Isolation Forest per fold (DELBOT task), as a
                     safety net for unseen generators; also a combined score.

The final model (Phase-1 train + all DELBOT) is saved and scored on the
official Phase-1 test to check that adding the circle task does not hurt web.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gbm_pipeline import (
    human_dt_pool,
    load_delbot_sessions,
    load_phase1_sessions,
    make_feature_table,
    stable_seed,
    timing_jitter,
)
from model.gbm_model import (
    EARLY_STOPPING_ROUNDS,
    FEATURE_COLUMNS_V2,
    FEATURE_SCHEMAS,
    LIGHTGBM_DEFAULT_PARAMS,
    PREFIX_GRID_S,
    TASK_CODES,
    TASK_COLUMN,
    predict,
    train_lightgbm,
)

MINIMUM_CLASS_SESSIONS = 50
HUMAN_FPR_TARGET = 0.05


def task_of_source(source: str) -> str:
    if source == "phase1":
        return "web_phase1"
    if source.startswith("delbot:"):
        return "circle_delbot"
    raise ValueError(f"Unknown task for source {source!r}")


def add_task_column(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["task"] = table["source"].map(task_of_source)
    table[TASK_COLUMN] = table["task"].map(TASK_CODES).astype(int)
    return table


def session_meta(table: pd.DataFrame) -> pd.DataFrame:
    meta = table[["session_id", "label", "family", "source", "task"]].drop_duplicates("session_id")
    if meta["session_id"].duplicated().any():
        raise ValueError("Session metadata is inconsistent across prefix rows")
    return meta.reset_index(drop=True)


def _fold_index(meta: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    strata = meta["family"].astype(str) + "|" + meta["source"].astype(str)
    # Merge strata too small to stratify into their family.
    counts = Counter(strata)
    strata = np.where(strata.map(counts) >= n_folds, strata, meta["family"].astype(str))
    folds = np.empty(len(meta), dtype=int)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, test_index) in enumerate(splitter.split(meta, strata)):
        folds[test_index] = fold
    return folds


def generator_holdout_folds(meta: pd.DataFrame, generator: str, n_folds: int, seed: int):
    """[(train_ids, test_ids)] over DELBOT sessions; generator never in train."""
    if generator not in set(meta.loc[meta.label == 1, "family"]):
        raise ValueError(f"Unknown bot generator {generator!r}")
    folds = _fold_index(meta, n_folds, seed)
    is_generator = (meta["family"] == generator).to_numpy()
    is_human = (meta["label"] == 0).to_numpy()
    out = []
    for fold in range(n_folds):
        in_fold = folds == fold
        train = set(meta.session_id[~in_fold & ~is_generator])
        test = set(meta.session_id[in_fold & (is_human | is_generator)])
        if train & test:
            raise RuntimeError("Session leaked across generator-holdout fold")
        out.append((train, test))
    return out


def human_source_holdout_folds(meta: pd.DataFrame, source: str, n_folds: int, seed: int):
    """[(train_ids, test_ids)] over DELBOT sessions; held-out human source never in train."""
    if source not in set(meta.loc[meta.label == 0, "source"]):
        raise ValueError(f"Unknown human source {source!r}")
    folds = _fold_index(meta, n_folds, seed)
    is_source = (meta["source"] == source).to_numpy()
    is_bot = (meta["label"] == 1).to_numpy()
    out = []
    for fold in range(n_folds):
        in_fold = folds == fold
        train = set(meta.session_id[~in_fold & ~is_source])
        test = set(meta.session_id[in_fold & (is_source | is_bot)])
        if train & test:
            raise RuntimeError("Session leaked across source-holdout fold")
        out.append((train, test))
    return out


def task_balanced_weights(table: pd.DataFrame) -> np.ndarray:
    """Each (task, label) cell gets equal total weight, split equally across
    its sessions, then across that session's prefix rows."""
    cell = table["task"].astype(str) + "|" + table["label"].astype(str)
    sessions_per_cell = table.groupby(cell)["session_id"].transform("nunique")
    rows_per_session = table.groupby("session_id")["session_id"].transform("size")
    weights = 1.0 / (sessions_per_cell.to_numpy() * rows_per_session.to_numpy())
    return (weights * len(table) / weights.sum()).astype(np.float64)


def fit_gbm(train: pd.DataFrame, columns: list[str], seed: int, num_boost_round: int):
    """Early-stopped fit with an inner, session-disjoint, (task,label)-stratified validation split."""
    meta = session_meta(train)
    strata = meta["task"] + "|" + meta["label"].astype(str)
    inner_train, inner_valid = train_test_split(
        meta["session_id"], test_size=0.15, random_state=seed, stratify=strata,
    )
    fit_rows = train[train.session_id.isin(set(inner_train))]
    valid_rows = train[train.session_id.isin(set(inner_valid))]
    model, _ = train_lightgbm(
        fit_rows,
        feature_columns=columns,
        num_boost_round=num_boost_round,
        valid_table=valid_rows,
        sample_weight=task_balanced_weights(fit_rows),
        valid_sample_weight=task_balanced_weights(valid_rows),
        seed=seed,
        categorical_columns=[TASK_COLUMN],
    )
    return model, valid_rows


def _anomaly_matrix(rows: pd.DataFrame, fill: pd.Series) -> np.ndarray:
    return rows[FEATURE_COLUMNS_V2].astype(float).fillna(fill).to_numpy()


def fit_human_anomaly(human_rows: pd.DataFrame, seed: int):
    fill = human_rows[FEATURE_COLUMNS_V2].astype(float).median()
    forest = IsolationForest(n_estimators=300, random_state=seed)
    forest.fit(_anomaly_matrix(human_rows, fill))
    return forest, fill


def anomaly_scores(forest, fill, rows: pd.DataFrame) -> np.ndarray:
    return -forest.score_samples(_anomaly_matrix(rows, fill))  # higher = more anomalous


def _bootstrap_auc_ci(labels, scores, seed, resamples=1000):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    values = []
    for _ in range(resamples):
        index = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        values.append(roc_auc_score(labels[index], scores[index]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def prefix_metrics(scored: pd.DataFrame, score_column: str, seed: int, threshold_column=None):
    out = {}
    for prefix in PREFIX_GRID_S:
        rows = scored[scored.prefix_seconds == prefix]
        labels = rows["label"].to_numpy(dtype=int)
        humans, bots = int((labels == 0).sum()), int((labels == 1).sum())
        if humans == 0 or bots == 0:
            continue
        scores = rows[score_column].to_numpy(dtype=float)
        metric = {
            "humans": humans,
            "bots": bots,
            "minimum_50_per_class_met": humans >= MINIMUM_CLASS_SESSIONS and bots >= MINIMUM_CLASS_SESSIONS,
            "roc_auc": float(roc_auc_score(labels, scores)),
            "roc_auc_95ci_session_bootstrap": _bootstrap_auc_ci(labels, scores, seed),
        }
        if threshold_column is not None:
            flagged = scores >= rows[threshold_column].to_numpy(dtype=float)
            metric["fpr_at_5pct_validation_human_threshold"] = float(flagged[labels == 0].mean())
            metric["tpr_at_5pct_validation_human_threshold"] = float(flagged[labels == 1].mean())
        out[f"{prefix:g}"] = metric
    return out


def stressed_bot_rows(sessions_by_id: dict, train_ids, test_bot_ids, seed: int) -> pd.DataFrame:
    """Feature rows for held-out bots after human-timing jitter. The interval
    pool comes only from DELBOT humans in the training fold."""
    pool = human_dt_pool([sessions_by_id[i] for i in sorted(train_ids)
                          if sessions_by_id[i].label == 0])
    jittered = [timing_jitter(sessions_by_id[i], pool, stable_seed(i, seed))
                for i in sorted(test_bot_ids)]
    return add_task_column(make_feature_table(jittered))


def run_holdout(phase1: pd.DataFrame, delbot: pd.DataFrame, folds, columns, seed, rounds,
                with_anomaly: bool, stress_sessions: dict | None = None):
    """Returns (scored test rows, stressed rows or None). Stressed rows are the
    fold's held-out humans unchanged plus its held-out bots with human timing."""
    scored, stressed = [], []
    for train_ids, test_ids in folds:
        train = pd.concat([phase1, delbot[delbot.session_id.isin(train_ids)]], ignore_index=True)
        test = delbot[delbot.session_id.isin(test_ids)].copy()
        model, valid_rows = fit_gbm(train, columns, seed, rounds)
        test["p_sup"] = predict(model, test, columns)
        if stress_sessions is not None:
            test_bot_ids = set(test.loc[test.label == 1, "session_id"])
            bots = stressed_bot_rows(stress_sessions, train_ids, test_bot_ids, seed)
            bots["p_sup"] = predict(model, bots, columns)
            stressed.append(pd.concat(
                [test.loc[test.label == 0, ["session_id", "label", "prefix_seconds", "p_sup"]],
                 bots[["session_id", "label", "prefix_seconds", "p_sup"]]],
                ignore_index=True))
        # Operating threshold: 95th percentile of supervised scores on the
        # inner-validation DELBOT humans (never on test).
        valid_humans = valid_rows[(valid_rows.label == 0) & (valid_rows.task == "circle_delbot")]
        if len(valid_humans):
            valid_p = predict(model, valid_humans, columns)
            test["thr_sup"] = float(np.quantile(valid_p, 1 - HUMAN_FPR_TARGET))
        else:
            test["thr_sup"] = np.inf
        if with_anomaly:
            human_train = train[(train.label == 0) & (train.task == "circle_delbot")
                                & ~train.session_id.isin(set(valid_rows.session_id))]
            forest, fill = fit_human_anomaly(human_train, seed)
            reference = np.sort(anomaly_scores(forest, fill, valid_humans))
            test["anomaly"] = anomaly_scores(forest, fill, test)
            # Percentile vs held-out validation humans puts both scores on [0, 1].
            anomaly_pct = np.searchsorted(reference, test["anomaly"].to_numpy(), side="right") / max(len(reference), 1)
            test["combined"] = np.maximum(test["p_sup"].to_numpy(), anomaly_pct)
        scored.append(test)
    return (pd.concat(scored, ignore_index=True),
            pd.concat(stressed, ignore_index=True) if stressed else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--annotation_groups", nargs="+",
                        default=["humans_and_moderate_bots", "humans_and_advanced_bots"])
    parser.add_argument("--archive", type=Path,
                        default=PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz")
    parser.add_argument("--schemas", nargs="+", default=["v2_task", "v1_task"],
                        choices=sorted(FEATURE_SCHEMAS))
    parser.add_argument("--final_schema", default="v2_task", choices=sorted(FEATURE_SCHEMAS))
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--num_boost_round", type=int, default=1000)
    parser.add_argument("--min_source_humans", type=int, default=MINIMUM_CLASS_SESSIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timing_stress", action="store_true",
                        help="Also score held-out bots re-timed with human inter-event intervals")
    parser.add_argument("--skip_source_holdout", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="Per-seed JSON report")
    parser.add_argument("--model_dir", type=Path, required=True, help="Final model output directory")
    args = parser.parse_args()

    phase1_train = add_task_column(make_feature_table(
        load_phase1_sessions(args.data_root, args.annotation_groups, split="train")))
    delbot_sessions = load_delbot_sessions(args.archive)
    delbot = add_task_column(make_feature_table(delbot_sessions))
    stress_sessions = ({s.session_id: s for s in delbot_sessions}
                       if args.timing_stress else None)
    meta = session_meta(delbot)
    generators = sorted(set(meta.loc[meta.label == 1, "family"]))
    human_counts = Counter(meta.loc[meta.label == 0, "source"])
    sources = sorted(s for s, n in human_counts.items() if n >= args.min_source_humans)
    print(f"DELBOT generators={generators}; human sources held out={sources} "
          f"(skipped <{args.min_source_humans}: "
          f"{sorted(set(human_counts) - set(sources))})", flush=True)

    report = {
        "seed": args.seed,
        "n_folds": args.n_folds,
        "note": (
            "DELBOT is a synthetic circle-drawing domain; sessions are disjoint "
            "but participant identity is unknown. Operating thresholds come from "
            "inner-validation DELBOT humans (5% FPR target), never from test."
        ),
        "delbot_sessions": {
            "humans_by_source": dict(sorted(human_counts.items())),
            "bots_by_generator": dict(sorted(Counter(meta.loc[meta.label == 1, "family"]).items())),
        },
        "generator_holdout": {},
        "source_holdout": {},
    }
    for schema in args.schemas:
        columns = FEATURE_SCHEMAS[schema]
        for generator in generators:
            folds = generator_holdout_folds(meta, generator, args.n_folds, args.seed)
            scored, stressed = run_holdout(phase1_train, delbot, folds, columns, args.seed,
                                           args.num_boost_round,
                                           with_anomaly=(schema == args.final_schema),
                                           stress_sessions=stress_sessions)
            entry = {"supervised": prefix_metrics(scored, "p_sup", args.seed, "thr_sup")}
            if stressed is not None:
                entry["supervised_timing_stress"] = prefix_metrics(stressed, "p_sup", args.seed)
            if "anomaly" in scored:
                entry["human_only_anomaly"] = prefix_metrics(scored, "anomaly", args.seed)
                entry["combined_max"] = prefix_metrics(scored, "combined", args.seed)
            report["generator_holdout"].setdefault(schema, {})[generator] = entry
            print(f"[{schema}] held-out generator {generator}: "
                  + json.dumps({p: round(m['roc_auc'], 3) for p, m in entry['supervised'].items()}),
                  flush=True)
        for source in ([] if args.skip_source_holdout else sources):
            folds = human_source_holdout_folds(meta, source, args.n_folds, args.seed)
            scored, _ = run_holdout(phase1_train, delbot, folds, columns, args.seed,
                                    args.num_boost_round, with_anomaly=False)
            entry = {"supervised": prefix_metrics(scored, "p_sup", args.seed, "thr_sup")}
            report["source_holdout"].setdefault(schema, {})[source] = entry
            print(f"[{schema}] held-out human source {source}: "
                  + json.dumps({p: round(m['roc_auc'], 3) for p, m in entry['supervised'].items()}),
                  flush=True)

    # Final model: Phase-1 train + all DELBOT. Scored only on official Phase-1 test.
    columns = FEATURE_SCHEMAS[args.final_schema]
    full = pd.concat([phase1_train, delbot], ignore_index=True)
    model, _ = fit_gbm(full, columns, args.seed, args.num_boost_round)
    phase1_test = add_task_column(make_feature_table(
        load_phase1_sessions(args.data_root, args.annotation_groups, split="test")))
    if set(phase1_test.session_id) & set(phase1_train.session_id):
        raise ValueError("Official Phase-1 test sessions overlap Phase-1 training sessions")
    phase1_test["p_sup"] = predict(model, phase1_test, columns)
    report["final_model_phase1_official_test"] = prefix_metrics(phase1_test, "p_sup", args.seed)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.model_dir / "gbm_model.txt"))
    (args.model_dir / "metadata.json").write_text(json.dumps({
        "model_type": "LightGBM binary classifier (multi-task)",
        "model_file": "gbm_model.txt",
        "feature_schema": args.final_schema,
        "feature_columns": columns,
        "task_column": TASK_COLUMN,
        "task_codes": TASK_CODES,
        "prefix_grid_seconds": list(PREFIX_GRID_S),
        "best_iteration": int(model.best_iteration or model.current_iteration()),
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "training_parameters": {**LIGHTGBM_DEFAULT_PARAMS, "seed": args.seed},
        "training_data": "Phase-1 official train annotations + all DELBOT sessions",
        "training_session_ids": sorted(set(full.session_id)),
        "validation_session_ids": [],
        "weighting": "Equal total weight per (task, label) cell; split across sessions, then prefix rows",
    }, indent=2), encoding="utf-8")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {args.out} and final model to {args.model_dir}")


if __name__ == "__main__":
    main()
