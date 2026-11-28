from types import SimpleNamespace

import numpy as np

from dataset.dataset import MouseWindowDataset, compute_feature_stats
from scripts.gbm_pipeline import GBMSession
from scripts.train import session_level_split
from scripts.train_mimnet import SessionBalancedBatchSampler, expand_prefix_sessions
from preprocessing.track_a_features import FEATURE_NAMES, build_prefix_session

ARGS = SimpleNamespace(normalize="session", screen_width=None, screen_height=None)


def _raw(count=400, step_s=0.01, seed=0):
    rng = np.random.default_rng(seed)
    t_ms = np.arange(count, dtype=np.float64) * step_s * 1000.0
    return {
        "session_id": f"s{seed}",
        "x": np.cumsum(rng.normal(2.0, 1.0, count)),
        "y": np.cumsum(rng.normal(0.5, 1.0, count)),
        "t": t_ms,
    }


def _gbm_session(index, label):
    raw = _raw(count=1200, seed=index)
    return GBMSession(
        session_id=f"{'bot' if label else 'human'}-{index}",
        label=label,
        family="moderate_bot" if label else "human",
        source="test",
        x=raw["x"],
        y=raw["y"],
        t_seconds=raw["t"] / 1000.0,
    )


def test_prefix_features_ignore_every_future_event():
    original = _raw()
    perturbed = {**original, "x": original["x"].copy(), "y": original["y"].copy()}
    cutoff = int(np.searchsorted(original["t"], 1000.0, side="right"))
    perturbed["x"][cutoff:] *= -50.0
    perturbed["y"][cutoff:] += 1e5

    a = build_prefix_session(original, 1, 1.0)
    b = build_prefix_session(perturbed, 1, 1.0)

    np.testing.assert_array_equal(a.features, b.features)
    np.testing.assert_array_equal(a.raw_xy, b.raw_xy)
    np.testing.assert_array_equal(a.aux, b.aux)
    np.testing.assert_array_equal(a.dt_raw, b.dt_raw)
    assert a.parent_session_id == "s0" and a.prefix_seconds == 1.0
    assert a.session_id == "s0@1s"


def test_prefix_bounds_are_prefix_local_not_whole_session():
    raw = _raw()
    prefix = build_prefix_session(raw, 0, 0.5)
    # Session normalization of the prefix alone puts its coordinates in [0, 1].
    assert prefix.raw_xy.min() >= -1e-6 and prefix.raw_xy.max() <= 1.0 + 1e-6
    assert np.isclose(prefix.raw_xy.max(), 1.0, atol=0.05)


def test_prefix_feature_dimensions_constant_and_finite():
    raw = _raw()
    for prefix in (0.5, 1.0, 2.0):
        data = build_prefix_session(raw, 0, prefix)
        assert data.features.shape[1] == len(FEATURE_NAMES)
        assert np.isfinite(data.features).all() and np.isfinite(data.aux).all()


def test_short_or_degenerate_prefixes_are_none_or_finite():
    raw = _raw(count=50)
    assert build_prefix_session(raw, 0, 5.0) is None  # session shorter than prefix
    two_events = {**raw, "x": raw["x"][:2], "y": raw["y"][:2], "t": raw["t"][:2]}
    assert build_prefix_session(two_events, 0, 0.005) is None
    still = {**raw, "x": np.zeros(50), "y": np.zeros(50)}
    data = build_prefix_session(still, 0, 0.3)
    assert data is not None
    assert np.isfinite(data.features).all() and np.isfinite(data.aux).all()


def test_split_happens_before_prefix_expansion():
    sessions = [_gbm_session(i, 0) for i in range(6)] + [_gbm_session(i, 1) for i in range(6)]
    train_base, val_base = session_level_split(sessions, 0.34, 0)
    train = expand_prefix_sessions(train_base, (0.5, 1.0, 5.0), ARGS)
    val = expand_prefix_sessions(val_base, (0.5, 1.0, 5.0), ARGS)

    assert not {s.group_id for s in train} & {s.group_id for s in val}
    assert {s.group_id for s in train} == {s.session_id for s in train_base}
    assert {s.prefix_seconds for s in train} == {0.5, 1.0, 5.0}


def test_prefixes_of_one_session_share_group_index_and_sampler_group():
    sessions = [_gbm_session(i, 0) for i in range(3)] + [_gbm_session(i, 1) for i in range(3)]
    examples = expand_prefix_sessions(sessions, (0.5, 1.0, 2.0), ARGS)
    dataset = MouseWindowDataset(examples, compute_feature_stats(examples), 64, 32)

    groups = {}
    for index in range(len(dataset)):
        item = dataset[index]
        parent = examples[item["session_idx"]].group_id
        groups.setdefault(parent, set()).add(item["group_idx"])
    assert all(len(indices) == 1 for indices in groups.values())
    assert len({next(iter(v)) for v in groups.values()}) == len(sessions)

    sampler = SessionBalancedBatchSampler(dataset, 16, seed=0)
    assert {len(v) for v in sampler.indices_by_class.values()} == {3}
    batch = next(iter(sampler))
    labels = [examples[dataset.items[i][0]].label for i in batch]
    assert labels.count(0) == labels.count(1)
