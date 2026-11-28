"""Demo feasibility check: does sliding-window web-task scoring separate humans from bots?

(a) Official Phase-1 test sessions (never used for training or tuning): sliding
    windows ending every --step_s seconds, scored with the web task flag.
(b) If demo/recordings/human_*.json exist: the presenter's own free mouse use vs
    the three demo bots (demo/bots.py), same windowing.

Reports window-level ROC-AUC per window length and per model. These recordings
are demo material only and are excluded from every reported project result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.bots import BOT_TYPES, generate  # noqa: E402
from demo.scorer import WINDOWS_S, DemoScorer  # noqa: E402
from scripts.gbm_pipeline import load_phase1_sessions  # noqa: E402


def _events_of(session) -> np.ndarray:
    return np.column_stack([session.x, session.y, session.t_seconds * 1000.0])


def _pool(scorer, recordings, step_s, max_windows):
    pooled = {m: {f"{w:g}": [] for w in WINDOWS_S} for m in scorer.models}
    for events in recordings:
        scores = scorer.sliding_scores(events, "web", step_s=step_s, max_windows=max_windows)
        for model, by_window in scores.items():
            for window, values in by_window.items():
                pooled[model][window].extend(values.tolist())
    return pooled


def _auc_table(human, bot):
    out = {}
    for model in human:
        out[model] = {}
        for window in human[model]:
            h, b = np.array(human[model][window]), np.array(bot[model][window])
            if len(h) and len(b):
                labels = np.r_[np.zeros(len(h)), np.ones(len(b))]
                out[model][window] = {
                    "auc": float(roc_auc_score(labels, np.r_[h, b])),
                    "human_windows": len(h),
                    "bot_windows": len(b),
                    "human_p95": float(np.quantile(h, 0.95)),
                    "bot_median": float(np.median(b)),
                }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gbm_dir", type=Path, default=PROJECT_ROOT / "checkpoints/multitask_gbm_seed_0")
    parser.add_argument("--mimnet", type=Path,
                        default=PROJECT_ROOT / "checkpoints/multitask_mimnet_seed_0/best_model.pt")
    parser.add_argument("--recordings", type=Path, default=PROJECT_ROOT / "demo/recordings")
    parser.add_argument("--step_s", type=float, default=1.0)
    parser.add_argument("--max_windows", type=int, default=60)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "demo/feasibility.json")
    args = parser.parse_args()

    scorer = DemoScorer(args.gbm_dir, args.mimnet)
    report = {"models": scorer.models, "note": __doc__.strip().splitlines()[0]}

    test = load_phase1_sessions(PROJECT_ROOT, ["humans_and_moderate_bots", "humans_and_advanced_bots"],
                                split="test")
    humans = [_events_of(s) for s in test if s.label == 0]
    bots = [_events_of(s) for s in test if s.label == 1]
    report["phase1_test_windows"] = _auc_table(
        _pool(scorer, humans, args.step_s, args.max_windows),
        _pool(scorer, bots, args.step_s, args.max_windows))
    report["phase1_test_sessions"] = {"humans": len(humans), "bots": len(bots)}
    print(json.dumps(report["phase1_test_windows"], indent=1))

    own = sorted(args.recordings.glob("human_*.json")) if args.recordings.is_dir() else []
    if own:
        recordings = [np.array(json.loads(p.read_text())["events"], dtype=float) for p in own]
        human = _pool(scorer, recordings, args.step_s, args.max_windows)
        report["own_recordings"] = {"files": len(own), "by_bot": {}}
        for bot_type in BOT_TYPES:
            bot_events = [generate(bot_type, seconds=60, seed=s) for s in range(5)]
            report["own_recordings"]["by_bot"][bot_type] = _auc_table(
                human, _pool(scorer, bot_events, args.step_s, args.max_windows))
        print(json.dumps(report["own_recordings"], indent=1))
    else:
        print(f"No own recordings in {args.recordings}; record some via the demo page.")
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
