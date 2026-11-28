"""Typicality-only probe: does surprise under a human-only motor prior detect bots?

A GRU motor prior (MoPE-Net Branch A design: 2-layer GRU, 5-component
bivariate Gaussian mixture over the next heading-relative step, Gaussian over
next log dt) is trained on human data only. A session's bot score is its mean
standardized surprise z = (NLL - predicted entropy - mu_h) / sigma_h, with
mu_h, sigma_h fitted on validation humans. No classifier is trained, so this
isolates the typicality signal. Nothing in mope/ is modified.

Conditions (--condition):
  A  web humans (Phase-1 train + Balabit + ShenStatic), event features only
  B  A + reference half of DELBOT humans
  C  A with event + neuromotor stroke features as GRU input
  D  B with stroke features

Evaluation: the held-out half of DELBOT humans vs every DELBOT bot (per
generator), and the official Phase-1 test (evaluation only, no selection).
Scores are reported for full, spatial-only (xy) and timing-only (dt) surprise,
one-sided (higher = bot) and two-sided (|mean z|).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from scripts.stroke_features import STROKE_FEATURE_DIM, causal_stroke_features  # noqa: E402
from mope.features import EVENT_FEATURE_DIM  # noqa: E402
from mope.model import _mixture_log_prob, _mixture_moment_entropy, _normal_log_prob  # noqa: E402

CONDITIONS = {
    "A": {"delbot_reference": False, "strokes": False},
    "B": {"delbot_reference": True, "strokes": False},
    "C": {"delbot_reference": False, "strokes": True},
    "D": {"delbot_reference": True, "strokes": True},
}
EVAL_PREFIXES = (0.5, 1.0, 2.0, 5.0)
MAX_TRAIN_EVENTS = 1500      # per-session cap for the human training pool
MAX_EVAL_SECONDS = 5.5
DELBOT_SPLIT_SEED = 1701
SCORE_KINDS = ("full", "xy", "dt")


# ---------------------------------------------------------------- data
class Seq:
    __slots__ = ("sid", "label", "source", "family", "group", "x", "tgt", "mask", "elapsed")

    def __init__(self, record, max_events=None, max_seconds=None):
        tr = record.trajectory
        end = len(tr.elapsed_seconds)
        if max_seconds is not None:
            end = int(np.searchsorted(tr.elapsed_seconds, max_seconds, side="right"))
        if max_events is not None:
            end = min(end, max_events)
        end = max(end, 1)
        base = tr.features[:end]
        strokes = causal_stroke_features(base, tr.elapsed_seconds[:end])
        self.sid, self.label = record.session_id, record.label
        self.source, self.family, self.group = record.source, record.family, record.group_id
        self.x = np.concatenate([base, strokes], axis=1).astype(np.float32)
        self.tgt = tr.incoming_targets[:end].astype(np.float32)
        self.mask = tr.target_mask[:end].astype(bool)
        self.elapsed = tr.elapsed_seconds[:end].astype(np.float32)


def load_all(args) -> dict[str, list[Seq]]:
    cache = args.cache
    if cache.is_file():
        with cache.open("rb") as handle:
            return pickle.load(handle)
    from mope.data import (load_balabit_human_records, load_delbot_records,
                           load_phase1_records, load_shen_human_records)
    groups = ["humans_and_moderate_bots", "humans_and_advanced_bots"]
    t0 = time.time()
    pools = {}
    pools["phase1_train_humans"] = [Seq(r, MAX_TRAIN_EVENTS) for r in
                                    load_phase1_records(PROJECT_ROOT, groups, "train") if r.label == 0]
    pools["balabit"] = [Seq(r, MAX_TRAIN_EVENTS) for r in load_balabit_human_records(args.balabit_dir)]
    print(f"phase1+balabit loaded {time.time()-t0:.0f}s", flush=True)
    pools["shen"] = [Seq(r, MAX_TRAIN_EVENTS) for r in load_shen_human_records(args.shen_dir)]
    print(f"shen loaded {len(pools['shen'])} {time.time()-t0:.0f}s", flush=True)
    delbot = load_delbot_records(args.archive)
    pools["delbot_humans"] = [Seq(r, MAX_TRAIN_EVENTS) for r in delbot if r.label == 0]
    pools["delbot_bots"] = [Seq(r, max_seconds=MAX_EVAL_SECONDS) for r in delbot if r.label == 1]
    pools["phase1_test"] = [Seq(r, max_seconds=MAX_EVAL_SECONDS) for r in
                            load_phase1_records(PROJECT_ROOT, groups, "test")]
    print(f"all loaded {time.time()-t0:.0f}s", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as handle:
        pickle.dump(pools, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return pools


def split_delbot_humans(humans: list[Seq]) -> tuple[list[Seq], list[Seq]]:
    """Session-level half split per source (participant identity is not available)."""
    rng = np.random.default_rng(DELBOT_SPLIT_SEED)
    reference, heldout = [], []
    by_source: dict[str, list[Seq]] = {}
    for seq in sorted(humans, key=lambda s: s.sid):
        by_source.setdefault(seq.source, []).append(seq)
    for items in by_source.values():
        order = rng.permutation(len(items))
        cut = len(items) // 2
        reference += [items[i] for i in order[:cut]]
        heldout += [items[i] for i in order[cut:]]
    return reference, heldout


def group_split(seqs: list[Seq], fraction: float, seed: int):
    groups = sorted({s.group for s in seqs})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * fraction)))
    val_groups = set(groups[:n_val])
    return [s for s in seqs if s.group not in val_groups], [s for s in seqs if s.group in val_groups]


# ---------------------------------------------------------------- model
class MotorPrior(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 64, components: int = 5):
        super().__init__()
        self.components = components
        self.embed = nn.Sequential(nn.Linear(input_dim, 48), nn.GELU())
        self.gru = nn.GRU(48, hidden, num_layers=2, batch_first=True)
        self.mixture = nn.Linear(hidden, components * 6)
        self.time = nn.Linear(hidden, 2)

    def forward(self, x, targets):
        """Per-position (xy_nll, dt_nll, xy_entropy, dt_entropy) for the target at
        position k, predicted from the hidden state at k-1 (position 0 is unscored)."""
        hidden, _ = self.gru(self.embed(x))
        b, n, _ = hidden.shape
        k = self.components
        raw = self.mixture(hidden[:, :-1]).reshape(-1, k, 6)
        logits, means = raw[..., 0], raw[..., 1:3]
        log_scales = raw[..., 3:5].clamp(-5.0, 3.0)
        rho = 0.95 * torch.tanh(raw[..., 5])
        time_out = self.time(hidden[:, :-1]).reshape(-1, 2)
        dt_mean, dt_log_scale = time_out[:, 0], time_out[:, 1].clamp(-5.0, 3.0)
        target = targets[:, 1:].reshape(-1, 3)
        xy_nll = -_mixture_log_prob(target[:, :2], logits, means, log_scales, rho)
        dt_nll = -_normal_log_prob(target[:, 2], dt_mean, dt_log_scale)
        xy_entropy = _mixture_moment_entropy(logits, means, log_scales, rho)
        dt_entropy = dt_log_scale + 0.5 * np.log(2 * np.pi * np.e)
        pad = lambda v: F.pad(v.reshape(b, n - 1), (1, 0))
        return pad(xy_nll), pad(dt_nll), pad(xy_entropy), pad(dt_entropy)


def make_batch(items, input_dim, device):
    n = max(len(i[0]) for i in items)
    x = np.zeros((len(items), n, input_dim), np.float32)
    tgt = np.zeros((len(items), n, 3), np.float32)
    mask = np.zeros((len(items), n), bool)
    for row, (xi, ti, mi) in enumerate(items):
        x[row, :len(xi)] = xi[:, :input_dim]
        tgt[row, :len(ti)] = ti
        mask[row, :len(mi)] = mi
    return (torch.from_numpy(x).to(device), torch.from_numpy(tgt).to(device),
            torch.from_numpy(mask).to(device))


def random_window(seq: Seq, rng, length: int):
    n = len(seq.x)
    start = int(rng.integers(0, max(1, n - length + 1)))
    mask = seq.mask[start:start + length].copy()
    mask[0] = False
    return seq.x[start:start + length], seq.tgt[start:start + length], mask


def train_prior(train: dict[str, list[Seq]], val: list[Seq], input_dim: int, args, device, log):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = MotorPrior(input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sources = [s for s in train if train[s]]
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            # source-balanced: each window picks a source uniformly, then a session
            items = []
            for _ in range(args.batch_size):
                pool = train[sources[rng.integers(len(sources))]]
                items.append(random_window(pool[rng.integers(len(pool))], rng, args.window))
            x, tgt, mask = make_batch(items, input_dim, device)
            xy, dt, _, _ = model(x, tgt)
            loss = (xy + dt)[mask].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        val_nll = validation_nll(model, val, input_dim, args, device)
        log(f"  epoch {epoch}: train_nll={np.mean(losses):.4f} val_human_nll={val_nll:.4f}")
        if val_nll < best - 1e-4:
            best, stale = val_nll, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def residuals(model, seqs: list[Seq], input_dim, args, device, max_events=None):
    """Per-sequence dict of per-event raw residuals (nll - entropy) for each score kind."""
    out = []
    model.eval()
    for i in range(0, len(seqs), args.eval_batch_size):
        chunk = seqs[i:i + args.eval_batch_size]
        items = [(s.x[:max_events], s.tgt[:max_events], s.mask[:max_events]) for s in chunk]
        x, tgt, mask = make_batch(items, input_dim, device)
        xy, dt, hxy, hdt = model(x, tgt)
        values = {"xy": (xy - hxy), "dt": (dt - hdt)}
        values["full"] = values["xy"] + values["dt"]
        values = {k: v.cpu().numpy() for k, v in values.items()}
        nll = (xy + dt).cpu().numpy()
        mask = mask.cpu().numpy()
        for row, s in enumerate(chunk):
            n = len(items[row][0])
            m = mask[row, :n]
            out.append({"mask": m, "nll": nll[row, :n], **{k: v[row, :n] for k, v in values.items()}})
    return out


def validation_nll(model, val, input_dim, args, device):
    res = residuals(model, val, input_dim, args, device, max_events=args.window * 2)
    values = np.concatenate([r["nll"][r["mask"]] for r in res])
    return float(values.mean())


def session_scores(res, seqs, calibration, prefix):
    """Mean standardized surprise over events with elapsed <= prefix."""
    scores = {k: [] for k in SCORE_KINDS}
    kept = []
    for r, s in zip(res, seqs):
        if s.elapsed[-1] < prefix:
            continue
        sel = r["mask"] & (s.elapsed[:len(r["mask"])] <= prefix)
        if sel.sum() < 3:
            continue
        kept.append(s)
        for k in SCORE_KINDS:
            mu, sd = calibration[k]
            z = np.clip((r[k][sel] - mu) / sd, -10, 10)
            scores[k].append(float(z.mean()))
    return kept, {k: np.asarray(v) for k, v in scores.items()}


def auc(labels, scores):
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return None
    return float(roc_auc_score(labels, scores))


def evaluate(model, pools, heldout_humans, calibration, input_dim, args, device):
    report = {"delbot": {}, "phase1_test": {}, "human_shift": {}}
    delbot = heldout_humans + pools["delbot_bots"]
    delbot_res = residuals(model, delbot, input_dim, args, device)
    phase1 = pools["phase1_test"]
    phase1_res = residuals(model, phase1, input_dim, args, device)
    for prefix in EVAL_PREFIXES:
        key = f"{prefix:g}"
        kept, scores = session_scores(delbot_res, delbot, calibration, prefix)
        labels = np.array([s.label for s in kept])
        families = np.array([s.family for s in kept])
        cell = {"humans": int((labels == 0).sum()), "bots": int((labels == 1).sum())}
        for kind in SCORE_KINDS:
            cell[f"{kind}_auc"] = auc(labels, scores[kind])
            cell[f"{kind}_abs_auc"] = auc(labels, np.abs(scores[kind]))
            cell[f"{kind}_human_mean_z"] = float(scores[kind][labels == 0].mean()) if (labels == 0).any() else None
            per = {}
            for fam in sorted(set(families[labels == 1])):
                sel = (labels == 0) | (families == fam)
                per[fam] = {"bots": int((families == fam).sum()),
                            "auc": auc(labels[sel], scores[kind][sel]),
                            "abs_auc": auc(labels[sel], np.abs(scores[kind][sel])),
                            "bot_mean_z": float(scores[kind][families == fam].mean())}
            cell[f"{kind}_per_generator"] = per
        report["delbot"][key] = cell

        kept, scores = session_scores(phase1_res, phase1, calibration, prefix)
        labels = np.array([s.label for s in kept])
        cell = {"humans": int((labels == 0).sum()), "bots": int((labels == 1).sum())}
        for kind in SCORE_KINDS:
            cell[f"{kind}_auc"] = auc(labels, scores[kind])
            cell[f"{kind}_abs_auc"] = auc(labels, np.abs(scores[kind]))
            cell[f"{kind}_human_mean_z"] = float(scores[kind][labels == 0].mean()) if (labels == 0).any() else None
            cell[f"{kind}_bot_mean_z"] = float(scores[kind][labels == 1].mean()) if (labels == 1).any() else None
        report["phase1_test"][key] = cell
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default="A")
    parser.add_argument("--build_cache_only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps_per_epoch", type=int, default=200)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--balabit_dir", type=Path, default=PROJECT_ROOT / "data" / "Balabit" / "training_files")
    parser.add_argument("--shen_dir", type=Path, default=PROJECT_ROOT / "data" / "shenstatic" / "shen-static" / "data")
    parser.add_argument("--archive", type=Path, default=PROJECT_ROOT / "data" / "DELBOT-Mouse" / "dataset.tar.gz")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "runs" / "typicality_probe" / "sequences.pkl")
    parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "results" / "typicality_probe")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    spec = CONDITIONS[args.condition]
    input_dim = EVENT_FEATURE_DIM + (STROKE_FEATURE_DIM if spec["strokes"] else 0)
    log = lambda m: print(m, flush=True)
    log(f"condition {args.condition} seed {args.seed} device {device} input_dim {input_dim}")

    pools = load_all(args)
    if args.build_cache_only:
        log("cache ready: " + ", ".join(f"{k}={len(v)}" for k, v in pools.items()))
        return
    reference, heldout = split_delbot_humans(pools["delbot_humans"])
    sources = {"phase1": pools["phase1_train_humans"], "balabit": pools["balabit"], "shen": pools["shen"]}
    if spec["delbot_reference"]:
        sources["delbot_reference"] = reference
    train, val = {}, []
    for name, seqs in sources.items():
        tr, va = group_split(seqs, 0.15, args.seed) if name != "delbot_reference" else \
            group_split([_regroup(s) for s in seqs], 0.15, args.seed)
        train[name], val = tr, val + va
    log("train sessions " + ", ".join(f"{k}={len(v)}" for k, v in train.items()) + f"; val={len(val)}")

    started = time.time()
    model = train_prior(train, val, input_dim, args, device, log)
    val_res = residuals(model, val, input_dim, args, device, max_events=args.window * 2)
    calibration = {}
    for kind in SCORE_KINDS:
        values = np.concatenate([r[kind][r["mask"]] for r in val_res])
        calibration[kind] = (float(values.mean()), float(max(values.std(), 1e-4)))
    report = evaluate(model, pools, heldout, calibration, input_dim, args, device)
    report.update({
        "condition": args.condition, "spec": spec, "seed": args.seed, "input_dim": input_dim,
        "train_sessions": {k: len(v) for k, v in train.items()}, "validation_sessions": len(val),
        "delbot_heldout_humans": len(heldout), "calibration": calibration,
        "train_seconds": round(time.time() - started, 1), "device": str(device),
        "note": ("Typicality-only (no classifier). DELBOT human split is session-level; participant "
                 "overlap between reference and held-out halves is unknown. Phase-1 test is used for "
                 "evaluation only; all conditions are reported, none selected on it."),
    })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.condition}_seed_{args.seed}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    d = report["delbot"]
    log(f"saved {out}; DELBOT full AUC by prefix: " +
        ", ".join(f"{p}={d[p]['full_auc']}" for p in d))


def _regroup(seq: Seq) -> Seq:
    """DELBOT group ids are whole device folders; split the reference half by session instead."""
    seq.group = seq.sid
    return seq


if __name__ == "__main__":
    main()
