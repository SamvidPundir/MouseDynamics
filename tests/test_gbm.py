import numpy as np
import pandas as pd

from scripts.gbm_pipeline import GBMSession
from scripts.train_gbm import _balanced_threshold, _cv_folds, _session_weights
from model.gbm_model import (
    FEATURE_COLUMNS,
    build_feature_table,
    extract_kinematic_features,
    predict,
    train_lightgbm,
)


def _session(session_id, label, family, offset=0.0, count=120):
    time = np.arange(count, dtype=np.float64) * 0.016
    phase = np.arange(count, dtype=np.float64) * (0.08 if label == 0 else 0.2)
    x = offset + np.cumsum(np.sin(phase) * 2.0 + 1.0)
    y = np.cumsum(np.cos(phase) * 1.5)
    return GBMSession(
        session_id=session_id,
        label=label,
        family=family,
        source="test",
        x=x,
        y=y,
        t_seconds=time,
    )


def test_gbm_prefix_features_are_causal_and_duration_qualified():
    time = np.arange(120, dtype=np.float64) * 0.016
    x = np.cumsum(np.sin(np.arange(120) / 4.0))
    y = np.cumsum(np.cos(np.arange(120) / 5.0))
    original = extract_kinematic_features(x, y, time, 0.5)
    changed_x = x.copy()
    changed_x[40:] += 1000.0
    perturbed = extract_kinematic_features(changed_x, y, time, 0.5)

    assert original == perturbed
    assert extract_kinematic_features(x[:20], y[:20], time[:20], 0.5)[
        "valid"
    ] is False


def test_gbm_features_reject_malformed_or_nonmonotonic_trajectories():
    for x, y, time in (
        (np.asarray([0.0, 1.0]), np.asarray([0.0]), np.asarray([0.0, 0.1])),
        (np.asarray([0.0, 1.0, 2.0]), np.asarray([0.0, 1.0, 2.0]),
         np.asarray([0.0, 0.1, 0.1])),
    ):
        try:
            extract_kinematic_features(x, y, time)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed trajectory input must fail loudly")


def test_gbm_feature_table_requires_labels_and_includes_prefix():
    session = _session("session-1", 0, "human")
    frame = session.as_frame()

    table = build_feature_table(
        {"session-1": frame},
        {"session-1": 0},
        prefix_grid=(0.5, 1.0),
    )

    assert set(table["prefix_seconds"]) == {0.5, 1.0}
    assert "prefix_seconds" in FEATURE_COLUMNS
    try:
        build_feature_table({"session-1": frame}, {}, prefix_grid=(0.5,))
    except ValueError as error:
        assert "Missing label" in str(error)
    else:
        raise AssertionError("Missing labels must fail")


def _three_family_sessions(per_family=10):
    return [
        _session(f"human-{index}", 0, "human", offset=index)
        for index in range(per_family)
    ] + [
        _session(f"moderate-{index}", 1, "moderate_bot", offset=index)
        for index in range(per_family)
    ] + [
        _session(f"advanced-{index}", 1, "advanced_bot", offset=index)
        for index in range(per_family)
    ]


def test_gbm_cv_folds_are_session_disjoint_stratified_and_complete():
    sessions = _three_family_sessions()
    folds = _cv_folds(sessions, 5, 8)

    assert len(folds) == 5
    all_ids = {session.session_id for session in sessions}
    seen_valid = []
    for train_ids, valid_ids in folds:
        assert not train_ids & valid_ids
        assert train_ids | valid_ids == all_ids
        seen_valid.extend(valid_ids)
        for family in ("human", "moderate_bot", "advanced_bot"):
            assert sum(
                session.family == family and session.session_id in valid_ids
                for session in sessions
            ) == 2
    assert sorted(seen_valid) == sorted(all_ids)


def test_gbm_cv_rejects_strata_smaller_than_fold_count():
    sessions = _three_family_sessions(per_family=3)
    try:
        _cv_folds(sessions, 5, 0)
    except ValueError as error:
        assert "at least 5" in str(error)
    else:
        raise AssertionError("Undersized strata must fail")


def test_gbm_balanced_threshold_separates_and_prefers_half_on_ties():
    labels = np.array([0, 0, 1, 1])
    assert _balanced_threshold(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 0.5
    threshold = _balanced_threshold(labels, np.array([0.6, 0.7, 0.8, 0.9]))
    assert 0.7 < threshold <= 0.8


def test_gbm_early_stopping_ignores_saturated_auc():
    """Regression: AUC hit 1.0 immediately on separable validation data and
    early stopping fired at iteration 2. Logloss keeps improving, so training
    must continue well past that."""
    sessions = _three_family_sessions(per_family=8)
    train_sessions = [s for s in sessions if not s.session_id.endswith(("-0", "-1"))]
    valid_sessions = [s for s in sessions if s.session_id.endswith(("-0", "-1"))]

    def table(items):
        return build_feature_table(
            {s.session_id: s.as_frame() for s in items},
            {s.session_id: s.label for s in items},
            prefix_grid=(0.5, 1.0),
        )

    train_table, valid_table = table(train_sessions), table(valid_sessions)
    model, _ = train_lightgbm(
        train_table,
        num_boost_round=200,
        valid_table=valid_table,
        sample_weight=_session_weights(train_table),
        valid_sample_weight=_session_weights(valid_table),
    )
    assert model.best_score["valid"]["auc"] == 1.0
    assert model.best_iteration > 20


def test_gbm_session_weights_balance_classes_and_prefix_rows():
    table = pd.DataFrame(
        {
            "session_id": ["h1", "h1", "h2", "b1"],
            "label": [0, 0, 0, 1],
        }
    )
    weights = _session_weights(table)
    human_total = weights[table["label"].to_numpy() == 0].sum()
    bot_total = weights[table["label"].to_numpy() == 1].sum()

    assert np.isclose(human_total, bot_total)
    assert np.isclose(weights[0], weights[1])


def test_gbm_lightgbm_train_predict_round_trip(tmp_path):
    sessions = [
        _session(f"human-{index}", 0, "human", offset=index)
        for index in range(8)
    ] + [
        _session(f"bot-{index}", 1, "bot", offset=index + 20)
        for index in range(8)
    ]
    train_sessions = [*sessions[:6], *sessions[8:14]]
    valid_sessions = [*sessions[6:8], *sessions[14:]]
    train_table = build_feature_table(
        {session.session_id: session.as_frame() for session in train_sessions},
        {session.session_id: session.label for session in train_sessions},
        prefix_grid=(0.5, 1.0),
    )
    valid_table = build_feature_table(
        {session.session_id: session.as_frame() for session in valid_sessions},
        {session.session_id: session.label for session in valid_sessions},
        prefix_grid=(0.5, 1.0),
    )
    model, columns = train_lightgbm(
        train_table,
        feature_columns=FEATURE_COLUMNS,
        num_boost_round=5,
        valid_table=valid_table,
        sample_weight=_session_weights(train_table),
        valid_sample_weight=_session_weights(valid_table),
        seed=3,
    )
    expected = predict(model, valid_table, columns)
    model_path = tmp_path / "gbm_model.txt"
    model.save_model(str(model_path))

    import lightgbm as lgb

    restored = lgb.Booster(model_file=str(model_path))
    actual = predict(restored, valid_table, columns)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
