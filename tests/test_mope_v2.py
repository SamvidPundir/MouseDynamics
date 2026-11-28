from pathlib import Path

import numpy as np
import pytest
import torch

from mope.features import build_causal_trajectory
from mope.model import MoPENet

V2 = dict(hidden_size=16, mixture_components=3, texture_channels=8, task_count=2, two_sided_typicality=True)


def _batch(count=40, seed=0):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(10, 25, count))
    x = np.cumsum(rng.normal(2, 3, count))
    y = np.cumsum(rng.normal(1, 3, count))
    tr = build_causal_trajectory("s", x, y, t)
    as_t = lambda a: torch.from_numpy(np.asarray(a))[None]
    return (as_t(tr.features), as_t(tr.incoming_targets), as_t(tr.elapsed_seconds).float(),
            torch.zeros(1, count, dtype=torch.bool), as_t(tr.target_mask))


@pytest.mark.parametrize("task", [0, 1])
def test_v2_streaming_step_matches_batched_forward(task):
    torch.manual_seed(3)
    model = MoPENet(**V2).eval()
    model.set_typicality_calibration(torch.randn(200) * 2 + 1)
    features, targets, elapsed, padding, target_mask = _batch()
    tasks = torch.tensor([task])
    with torch.no_grad():
        batched = model(features, targets, elapsed, padding, target_mask, task_ids=tasks)
        state = model.init_state(1)
        logits = []
        for i in range(features.shape[1]):
            out, state = model.step(features[:, i], elapsed[:, i], state, incoming_target=targets[:, i],
                                    target_valid=target_mask[:, i], valid=~padding[:, i], task_ids=tasks)
            logits.append(out["logits"])
    torch.testing.assert_close(batched["logits"], torch.stack(logits, dim=1), rtol=0.0, atol=1e-5)


def test_v2_outputs_ignore_future_events_and_task_changes_output():
    torch.manual_seed(5)
    model = MoPENet(**V2).eval()
    features, targets, elapsed, padding, target_mask = _batch()
    changed_f, changed_t = features.clone(), targets.clone()
    cut = 15
    changed_f[:, cut + 1:] += 50.0
    changed_t[:, cut + 1:] -= 20.0
    tasks = torch.tensor([1])
    with torch.no_grad():
        a = model(features, targets, elapsed, padding, target_mask, task_ids=tasks)
        b = model(changed_f, changed_t, elapsed, padding, target_mask, task_ids=tasks)
        other = model(features, targets, elapsed, padding, target_mask, task_ids=torch.tensor([0]))
    torch.testing.assert_close(a["logits"][:, :cut + 1], b["logits"][:, :cut + 1], rtol=0.0, atol=1e-6)
    assert not torch.allclose(a["logits"], other["logits"])


def test_default_mope_is_unchanged_and_old_checkpoint_loads():
    model = MoPENet()
    assert not hasattr(model, "task_embedding") and model.typicality_feature_dim == 5
    checkpoint = Path("runs/mope_all_humans_seed_0/best_model.pt")
    if not checkpoint.is_file():
        pytest.skip("original MoPE checkpoint not present")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restored = MoPENet(**saved["model_config"])
    restored.load_state_dict(saved["model_state"])


@pytest.mark.parametrize("cfg", [
    dict(hidden_size=16, mixture_components=3, texture_channels=8, task_count=2, use_typicality=False),
    dict(hidden_size=16, mixture_components=3, texture_channels=8, task_count=2, use_typicality=False,
         use_gru=False),
])
def test_prior_ablations_stream_match_and_stay_causal(cfg):
    torch.manual_seed(7)
    model = MoPENet(**cfg).eval()
    assert model.typicality_feature_dim == 0
    assert hasattr(model, "gru") == cfg.get("use_gru", True)
    features, targets, elapsed, padding, target_mask = _batch()
    tasks = torch.tensor([1])
    with torch.no_grad():
        batched = model(features, targets, elapsed, padding, target_mask, task_ids=tasks)
        state = model.init_state(1)
        logits = []
        for i in range(features.shape[1]):
            out, state = model.step(features[:, i], elapsed[:, i], state, incoming_target=targets[:, i],
                                    target_valid=target_mask[:, i], valid=~padding[:, i], task_ids=tasks)
            logits.append(out["logits"])
        changed = features.clone()
        changed[:, 16:] += 50.0
        later = model(changed, targets, elapsed, padding, target_mask, task_ids=tasks)
    torch.testing.assert_close(batched["logits"], torch.stack(logits, dim=1), rtol=0.0, atol=1e-5)
    torch.testing.assert_close(batched["logits"][:, :16], later["logits"][:, :16], rtol=0.0, atol=1e-6)


def test_typicality_without_gru_is_rejected():
    with pytest.raises(ValueError):
        MoPENet(use_gru=False)
