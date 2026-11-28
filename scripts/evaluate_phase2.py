"""Cross-dataset test: final multi-task models (trained on Phase-1 + DELBOT) scored on Phase-2.

Phase-2 is a separate web bot-detection collection (same task family as
Phase-1, different sessions, users and recording period). Labels come from
the data folders (humans/ vs bots/). Caveat: Phase-2 humans and bots were
recorded on different servers and dates.

Models: multi-task GBM seeds in runs/multitask_gbm_seed_*, multi-task MIM-Net
runs/multitask_mimnet_seed_0. Every session gets the web task flag. Scores are
causal prefixes (first W seconds). Operating threshold per model and prefix =
95th percentile of the model's scores on Phase-1 *training* humans (in-sample
for those humans; nothing is fitted on Phase-2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import roc_auc_score  # noqa: E402

from scripts.gbm_pipeline import load_phase1_sessions, load_phase2_sessions  # noqa: E402
from model.gbm_model import TASK_CODES, TASK_COLUMN, extract_kinematic_features, predict  # noqa: E402

PREFIXES = (0.5, 1.0, 2.0, 5.0)
GROUPS = ["humans_and_moderate_bots", "humans_and_advanced_bots"]


def group_bootstrap_ci(labels, scores, groups, seed=0, resamples=1000):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"y": labels, "s": scores, "g": groups})
    index = frame.groupby("g").indices
    keys = list(index)
    values = []
    for _ in range(resamples):
        pick = np.concatenate([index[k] for k in rng.choice(keys, len(keys))])
        y = frame.y.values[pick]
        if y.min() != y.max():
            values.append(roc_auc_score(y, frame.s.values[pick]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def gbm_scores(model_dir: Path, sessions) -> pd.DataFrame:
    import lightgbm as lgb

    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(model_dir / meta["model_file"]))
    rows, keys = [], []
    for session in sessions:
        for prefix in PREFIXES:
            feats = extract_kinematic_features(session.x, session.y, session.t_seconds, prefix_seconds=prefix)
            if feats.get("valid", False):
                feats["prefix_seconds"] = prefix
                feats[TASK_COLUMN] = TASK_CODES["web_phase1"]
                rows.append(feats)
                keys.append((session.session_id, session.label, session.family, prefix))
    p = predict(booster, pd.DataFrame(rows), meta["feature_columns"])
    out = pd.DataFrame(keys, columns=["session_id", "label", "family", "prefix_seconds"])
    out["p"] = p
    return out


def mimnet_scores(checkpoint: Path, sessions) -> pd.DataFrame:
    import torch

    from dataset.dataset import FeatureStats, RawCoordinateStats
    from scripts.train_multitask_mimnet import build_examples, gather, score
    from model.mim_net import MIMNet

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = MIMNet(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    stats = ckpt["feature_stats"]
    fit = {"feature_stats": FeatureStats(stats["mean"], stats["std"], stats["aux_mean"], stats["aux_std"]),
           "raw_stats": RawCoordinateStats(ckpt["raw_stats"]["mean"], ckpt["raw_stats"]["std"])}
    saved = ckpt["args"]
    args = argparse.Namespace(normalize=saved["normalize"], screen_width=saved["screen_width"],
                              screen_height=saved["screen_height"], window_len=saved["window_len"],
                              stride=saved["stride"], batch_size=64)
    by_parent = build_examples(sessions, PREFIXES, args)
    examples = gather(by_parent, by_parent.keys())
    with torch.no_grad():
        p = score(model, fit, examples, args, torch.device("cpu"))
    family = {s.session_id: s.family for s in sessions}
    return pd.DataFrame({"session_id": [e.group_id for e in examples], "label": [int(e.label) for e in examples],
                         "family": [family[e.group_id] for e in examples],
                         "prefix_seconds": [float(e.prefix_seconds) for e in examples], "p": p})


def evaluate(phase2: pd.DataFrame, phase1_humans: pd.DataFrame, groups: dict) -> dict:
    out = {}
    for prefix in PREFIXES:
        rows = phase2[np.isclose(phase2.prefix_seconds, prefix)]
        ref = phase1_humans[np.isclose(phase1_humans.prefix_seconds, prefix)]
        if rows.label.nunique() < 2 or ref.empty:
            continue
        threshold = float(np.quantile(ref.p, 0.95))
        humans, bots = rows[rows.label == 0], rows[rows.label == 1]
        cell = {
            "humans": int(len(humans)), "bots": int(len(bots)),
            "roc_auc": float(roc_auc_score(rows.label, rows.p)),
            "roc_auc_95ci": group_bootstrap_ci(rows.label.values, rows.p.values,
                                               rows.session_id.map(groups).values),
            "threshold_from_phase1_train_humans": threshold,
            "fpr_at_threshold": float((humans.p >= threshold).mean()),
            "tpr_at_threshold": float((bots.p >= threshold).mean()),
        }
        for family in ("moderate_bot", "advanced_bot"):
            sub = rows[(rows.label == 0) | (rows.family == family)]
            cell[f"{family}_roc_auc"] = float(roc_auc_score(sub.label, sub.p))
            cell[f"{family}_tpr_at_threshold"] = float((rows[rows.family == family].p >= threshold).mean())
        out[f"{prefix:g}"] = cell
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "phase2_transfer" / "summary.json")
    args = parser.parse_args()

    phase2, groups = load_phase2_sessions(PROJECT_ROOT)
    phase1_humans = [s for s in load_phase1_sessions(PROJECT_ROOT, GROUPS, split="train") if s.label == 0]
    print(f"Phase-2: {len(phase2)} sessions; Phase-1 train humans for thresholds: {len(phase1_humans)}", flush=True)

    report = {
        "note": __doc__.strip(),
        "phase2_sessions": {f: int(sum(s.family == f for s in phase2)) for f in ("human", "moderate_bot", "advanced_bot")},
        "phase2_human_users": len({groups[s.session_id] for s in phase2 if s.label == 0}),
        "gbm": {}, "mimnet": {},
    }
    for model_dir in sorted((PROJECT_ROOT / "runs").glob("multitask_gbm_seed_*")):
        report["gbm"][model_dir.name] = evaluate(gbm_scores(model_dir, phase2), gbm_scores(model_dir, phase1_humans),
                                                 groups)
        print(model_dir.name, {p: round(c["roc_auc"], 3) for p, c in report["gbm"][model_dir.name].items()}, flush=True)
    checkpoint = PROJECT_ROOT / "runs" / "multitask_mimnet_seed_0" / "best_model.pt"
    report["mimnet"]["multitask_mimnet_seed_0"] = evaluate(mimnet_scores(checkpoint, phase2),
                                                           mimnet_scores(checkpoint, phase1_humans), groups)
    print("mimnet", {p: round(c["roc_auc"], 3) for p, c in report["mimnet"]["multitask_mimnet_seed_0"].items()})

    gbm_runs = list(report["gbm"].values())
    report["gbm_mean_over_seeds"] = {
        p: {k: float(np.mean([r[p][k] for r in gbm_runs])) for k in gbm_runs[0][p]
            if not isinstance(gbm_runs[0][p][k], list)}
        for p in gbm_runs[0]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
