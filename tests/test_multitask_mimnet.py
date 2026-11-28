import argparse

import numpy as np
import pandas as pd

from scripts.gbm_pipeline import GBMSession, human_dt_pool, stable_seed, timing_jitter
from scripts.train_mimnet import SessionBalancedBatchSampler
from scripts.train_multitask_gbm import generator_holdout_folds
from scripts.train_multitask_mimnet import build_examples, inner_split, session_table
from model.gbm_model import TASK_CODES


def _session(sid, label, source, family, n=200, dt=0.016, seed=0):
    rng = np.random.default_rng(seed)
    t = np.cumsum(np.full(n, dt)) - dt
    return GBMSession(sid, label, family, source,
                      np.cumsum(rng.normal(size=n)), np.cumsum(rng.normal(size=n)), t)


def _args():
    return argparse.Namespace(normalize="session", screen_width=None, screen_height=None)


def test_task_flag_is_third_aux_entry():
    sessions = [_session("w1", 0, "phase1", "human"),
                _session("c1", 1, "delbot:circles_bot_gan", "gan", seed=1)]
    examples = build_examples(sessions, (0.5, 1.0), _args())
    for parent, task in (("w1", "web_phase1"), ("c1", "circle_delbot")):
        assert examples[parent]
        for example in examples[parent]:
            assert example.aux.shape == (3,)
            assert example.aux[2] == TASK_CODES[task]
            assert example.group_id == parent


def test_timing_jitter_keeps_path_and_count_and_changes_dt():
    bot = _session("b", 1, "delbot:circles_bot_pynput", "pynput")
    human = GBMSession("h", 0, "human", "delbot:circles_human_pc1",
                       np.zeros(5), np.zeros(5), np.array([0.0, 0.01, 0.05, 0.06, 0.2]))
    pool = human_dt_pool([human, bot])
    np.testing.assert_allclose(np.sort(pool), [0.01, 0.01, 0.04, 0.14])
    out = timing_jitter(bot, pool, stable_seed("b", 0))
    np.testing.assert_array_equal(out.x, bot.x)
    np.testing.assert_array_equal(out.y, bot.y)
    assert len(out.t_seconds) == len(bot.t_seconds)
    assert np.all(np.diff(out.t_seconds) > 0)
    assert set(np.round(np.diff(out.t_seconds), 6)) <= set(np.round(pool, 6))
    assert not np.allclose(np.diff(out.t_seconds), np.diff(bot.t_seconds))
    # Deterministic per session and seed.
    np.testing.assert_array_equal(out.t_seconds, timing_jitter(bot, pool, stable_seed("b", 0)).t_seconds)


def test_strata_sampler_draws_every_task_label_cell():
    class Session:
        def __init__(self, label):
            self.label = label

    class Dataset:
        def __init__(self, labels):
            self.sessions = [Session(label) for label in labels]
            self.items = [(i, 0) for i in range(len(labels))]
            self.group_of_session = list(range(len(labels)))

        def __len__(self):
            return len(self.items)

    # 2 web sessions per class vs 200 circle sessions per class.
    labels = [0, 0, 1, 1] + [0] * 200 + [1] * 200
    strata = ["web"] * 4 + ["circle"] * 400
    dataset = Dataset(labels)
    sampler = SessionBalancedBatchSampler(dataset, 32, seed=0, max_batches=200,
                                          strata_of_session=strata)
    drawn = [i for batch in sampler for i in batch]
    web_share = np.mean([strata[i] == "web" for i in drawn])
    assert 0.4 < web_share < 0.6  # task-balanced, not 1% as raw counts would give
    for label in (0, 1):
        for stratum in ("web", "circle"):
            assert any(labels[i] == label and strata[i] == stratum for i in drawn)


def test_inner_split_is_disjoint_and_stratified():
    sessions = ([_session(f"w{i}", i % 2, "phase1", "human" if i % 2 == 0 else "moderate_bot")
                 for i in range(20)]
                + [_session(f"c{i}", i % 2, "delbot:circles_human_pc1" if i % 2 == 0
                            else "delbot:circles_bot_gan", "human" if i % 2 == 0 else "gan")
                   for i in range(40)])
    meta = session_table(sessions)
    train, valid = inner_split(meta, set(meta.session_id), seed=0)
    assert not set(train) & set(valid)
    assert set(train) | set(valid) == set(meta.session_id)
    cells = meta.set_index("session_id").loc[valid]
    assert cells.groupby(["task", "label"]).size().min() >= 1


def test_mimnet_uses_gbm_folds():
    rows = [(f"h{i}", 0, "human", "delbot:circles_human_pc1") for i in range(30)]
    rows += [(f"g{i}", 1, "gan", "delbot:circles_bot_gan") for i in range(20)]
    rows += [(f"p{i}", 1, "pynput", "delbot:circles_bot_pynput") for i in range(20)]
    meta = pd.DataFrame(rows, columns=["session_id", "label", "family", "source"])
    meta["task"] = "circle_delbot"
    a = generator_holdout_folds(meta, "gan", 5, 3)
    b = generator_holdout_folds(meta.copy(), "gan", 5, 3)
    assert a == b
