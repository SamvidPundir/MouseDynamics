import numpy as np
import pandas as pd

from scripts.train_multitask_gbm import (
    add_task_column,
    generator_holdout_folds,
    human_source_holdout_folds,
    session_meta,
    task_balanced_weights,
)
from model.gbm_model import (
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_V2,
    FEATURE_SCHEMAS,
    TASK_COLUMN,
    TIMING_ARTIFACT_COLUMNS,
)


def _meta():
    rows = []
    for source, count in (("delbot:circles_human_pc1", 20), ("delbot:circles_human_vm", 15)):
        rows += [(f"{source}/{i}", 0, "human", source) for i in range(count)]
    for family, count in (("gan", 20), ("pynput", 15), ("pyhm", 10)):
        rows += [(f"{family}/{i}", 1, family, f"delbot:circles_bot_{family}") for i in range(count)]
    meta = pd.DataFrame(rows, columns=["session_id", "label", "family", "source"])
    meta["task"] = "circle_delbot"
    return meta


def test_v2_schema_excludes_timing_artifacts_and_keeps_order():
    assert not set(TIMING_ARTIFACT_COLUMNS) & set(FEATURE_COLUMNS_V2)
    assert FEATURE_COLUMNS_V2 == [c for c in FEATURE_COLUMNS if c in FEATURE_COLUMNS_V2]
    assert FEATURE_SCHEMAS["v2_task"][-1] == TASK_COLUMN
    assert TASK_COLUMN not in FEATURE_SCHEMAS["v2"]


def test_generator_holdout_never_trains_on_heldout_generator():
    meta = _meta()
    all_ids = set(meta.session_id)
    for generator in ("gan", "pynput", "pyhm"):
        folds = generator_holdout_folds(meta, generator, 5, 0)
        generator_ids = set(meta.session_id[meta.family == generator])
        human_ids = set(meta.session_id[meta.label == 0])
        tested = []
        for train, test in folds:
            assert not train & test
            assert not train & generator_ids
            assert test <= generator_ids | human_ids
            tested += list(test)
        # every human and every held-out-generator bot is scored exactly once
        assert sorted(tested) == sorted(generator_ids | human_ids)
        assert set(tested) <= all_ids


def test_human_source_holdout_folds_are_disjoint_and_exclude_source():
    meta = _meta()
    source = "delbot:circles_human_vm"
    source_ids = set(meta.session_id[meta.source == source])
    bot_ids = set(meta.session_id[meta.label == 1])
    tested = []
    for train, test in human_source_holdout_folds(meta, source, 5, 1):
        assert not train & test
        assert not train & source_ids
        assert test <= source_ids | bot_ids
        tested += list(test)
    assert sorted(tested) == sorted(source_ids | bot_ids)


def test_unknown_holdout_names_fail():
    meta = _meta()
    for call, name in ((generator_holdout_folds, "human"), (human_source_holdout_folds, "nope")):
        try:
            call(meta, name, 5, 0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{call.__name__} accepted {name!r}")


def test_task_column_and_balanced_weights():
    table = pd.DataFrame({
        "session_id": ["w1", "w1", "w2", "c1", "c2", "c3", "c4"],
        "label": [0, 0, 1, 0, 0, 0, 1],
        "family": ["human", "human", "moderate_bot", "human", "human", "human", "gan"],
        "source": ["phase1", "phase1", "phase1"] + ["delbot:circles_human_pc1"] * 3 + ["delbot:circles_bot_gan"],
    })
    table = add_task_column(table)
    assert table[TASK_COLUMN].tolist() == [0, 0, 0, 1, 1, 1, 1]
    weights = task_balanced_weights(table)
    cell = table["task"] + "|" + table["label"].astype(str)
    totals = pd.Series(weights).groupby(cell.values).sum()
    np.testing.assert_allclose(totals.values, totals.values[0])
    assert np.isclose(weights[0], weights[1])
    assert len(session_meta(table)) == 6
