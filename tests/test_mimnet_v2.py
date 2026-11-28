import pytest
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.gbm_pipeline import GBMSession, load_phase2_sessions
from scripts.train_multitask_mimnet import (session_table, set_augmentation_sessions,
                                          timing_augmented_examples)
from model.mim_net import MIMNet


def _inputs(batch=4, length=24, engineered_dim=12, aux_dim=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.rand(batch, length, 3, generator=g).cumsum(1)
    return (raw, torch.randn(batch, length, engineered_dim, generator=g),
            torch.rand(batch, length, generator=g).cumsum(1),
            torch.zeros(batch, length, dtype=torch.bool), torch.randn(batch, aux_dim, generator=g))


def test_view_dropout_default_matches_original_and_is_train_only():
    torch.manual_seed(0)
    original = MIMNet(engineered_dim=12, aux_dim=3)
    v2 = MIMNet(engineered_dim=12, aux_dim=3, view_dropout=0.5)
    v2.load_state_dict(original.state_dict())  # same parameters, no new weights
    original.eval()
    v2.eval()
    x = _inputs()
    np.testing.assert_allclose(original(*x)["logits"].detach(), v2(*x)["logits"].detach())
    v2.train()
    torch.manual_seed(1)
    trained = v2(*x)["logits"]
    assert torch.isfinite(trained).all()


def test_view_dropout_changes_training_outputs_for_both_fusions():
    for fusion in ("gated", "concat"):
        torch.manual_seed(0)
        model = MIMNet(engineered_dim=12, aux_dim=3, fusion=fusion, view_dropout=0.9, dropout=0.0)
        model.train()
        x = _inputs(batch=32)
        torch.manual_seed(5)
        with_drop = model(*x)["logits"]
        model.view_dropout = 0.0
        torch.manual_seed(5)
        without = model(*x)["logits"]
        assert not torch.allclose(with_drop, without)


def _session(sid, label, dt_ms, n=200, source="phase1"):
    t = np.cumsum(np.full(n, dt_ms)) / 1000.0
    angle = np.linspace(0, 6, n)
    return GBMSession(sid, label, "human" if label == 0 else "bot", source,
                      300 + 200 * np.sin(angle), 300 + 150 * np.cos(angle), t)


def test_timing_augmentation_keeps_labels_and_parent_ids():
    rng = np.random.default_rng(0)
    humans = [_session(f"h{i}", 0, 16) for i in range(4)]
    for h in humans:
        h.t_seconds[:] = np.cumsum(rng.lognormal(np.log(0.017), 0.4, len(h.t_seconds)))
    bots = [_session(f"b{i}", 1, 16) for i in range(8)]
    sessions = humans + bots
    set_augmentation_sessions(sessions)
    meta = session_table(sessions)
    task_of = dict(zip(meta.session_id, meta.task))
    args = argparse.Namespace(prefix_grid=(0.5, 1.0), window_len=128, stride=64, normalize="session",
                              screen_width=None, screen_height=None)
    extra = timing_augmented_examples([s.session_id for s in sessions], task_of, fold_seed=3, args=args,
                                      probability=1.0)
    assert extra, "every bot should be jittered at probability 1"
    assert {e.group_id for e in extra} <= {b.session_id for b in bots}
    assert all(int(e.label) == 1 for e in extra)
    # only ids passed in as training ids may be jittered
    none = timing_augmented_examples([h.session_id for h in humans], task_of, fold_seed=3, args=args,
                                     probability=1.0)
    assert none == []


@pytest.mark.skipif(
    not Path("data/phase2/data/mouse_movements").is_dir(),
    reason="needs the Phase-2 dataset in data/phase2 (see data/README.md)",
)
def test_phase2_loader_counts_and_groups():
    sessions, groups = load_phase2_sessions(".")
    families = {f: sum(s.family == f for s in sessions) for f in ("human", "moderate_bot", "advanced_bot")}
    assert families["moderate_bot"] == 120 and families["advanced_bot"] == 120
    assert families["human"] == 59
    assert all(s.session_id.startswith("p2:") and s.source == "phase1" for s in sessions)
    humans = [s for s in sessions if s.label == 0]
    assert len({groups[s.session_id] for s in humans}) < len(humans)  # users own several sessions


def test_time_encoding_and_position_ablations():
    x = _inputs(engineered_dim=12)
    torch.manual_seed(0)
    original = MIMNet(engineered_dim=12, aux_dim=3)
    assert "raw_encoder.time2vec.linear_w" in original.state_dict()
    assert "engineered_keep" not in original.state_dict()  # non-persistent: old checkpoints unchanged
    for encoding in ("index", "none"):
        model = MIMNet(engineered_dim=12, aux_dim=3, time_encoding=encoding).eval()
        assert not any("time2vec" in k for k in model.state_dict())
        assert torch.isfinite(model(*x)["logits"]).all()
    # no time encoding: the shared-time inputs no longer matter
    model = MIMNet(engineered_dim=12, aux_dim=3, time_encoding="none", fusion="engineered").eval()
    shifted = list(x)
    shifted[2] = x[2] + 100.0
    torch.testing.assert_close(model(*x)["logits"], model(*shifted)["logits"])
    # no position: absolute x/y and the listed engineered columns have no effect
    model = MIMNet(engineered_dim=12, aux_dim=3, use_position=False, engineered_position_indices=(8, 9)).eval()
    moved = [t.clone() for t in x]
    moved[0][..., :2] += 37.0          # translate the whole path: dx, dy unchanged
    moved[1][..., 8:10] = torch.randn_like(moved[1][..., 8:10])
    torch.testing.assert_close(model(*x)["logits"], model(*moved)["logits"])
    with pytest.raises(ValueError):
        MIMNet(engineered_dim=12, aux_dim=3, use_position=False)
