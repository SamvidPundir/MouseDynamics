import json

import numpy as np

from scripts.evaluate_mimnet_delbot import (
    _make_prefix_session,
    _read_gbm_predictions,
)
from scripts.gbm_pipeline import GBMSession


def _session(session_id="delbot/test/session.txt", count=12):
    time = np.arange(count, dtype=np.float64) * 0.1
    phase = np.arange(count, dtype=np.float64) * 0.2
    return GBMSession(
        session_id=session_id,
        label=1,
        family="gan",
        source="delbot:circles_bot_gan",
        x=np.cumsum(np.cos(phase)),
        y=np.cumsum(np.sin(phase)),
        t_seconds=time,
    )


def test_mimnet_delbot_prefix_features_ignore_future_events():
    original = _session()
    perturbed = _session()
    perturbed_x = perturbed.x.copy()
    perturbed_y = perturbed.y.copy()
    perturbed_x[6:] += 10000
    perturbed_y[6:] -= 10000
    perturbed = GBMSession(
        **{
            **original.__dict__,
            "x": perturbed_x,
            "y": perturbed_y,
        }
    )

    original_prefix = _make_prefix_session(original, 0.5, "session", None, None)
    perturbed_prefix = _make_prefix_session(perturbed, 0.5, "session", None, None)

    np.testing.assert_array_equal(original_prefix.features, perturbed_prefix.features)
    np.testing.assert_array_equal(original_prefix.raw_xy, perturbed_prefix.raw_xy)
    np.testing.assert_array_equal(original_prefix.aux, perturbed_prefix.aux)


def test_mimnet_delbot_requires_gbm_eligible_prefix():
    session = _session(count=5)

    try:
        _make_prefix_session(session, 1.0, "session", None, None)
    except ValueError as error:
        assert "shorter" in str(error)
    else:
        raise AssertionError("A shorter-than-prefix session must fail")


def test_mimnet_prefix_builder_accepts_three_event_gbm_session():
    session = _session(count=6)
    short_prefix = GBMSession(
        session_id=session.session_id,
        label=session.label,
        family=session.family,
        source=session.source,
        x=session.x[:3],
        y=session.y[:3],
        t_seconds=session.t_seconds[:3],
    )

    data = _make_prefix_session(short_prefix, 0.2, "session", None, None)

    assert data.features.shape == (1, 12)


def test_gbm_prediction_rows_are_unique_by_session_and_prefix(tmp_path):
    report_path = tmp_path / "gbm.json"
    report_path.write_text(
        json.dumps({
            "target": "delbot",
            "predictions": [
                {
                    "session_id": "delbot/test/session.txt",
                    "prefix_seconds": 0.5,
                    "label": 1,
                    "p_bot": 0.7,
                    "source": "delbot:circles_bot_gan",
                    "family": "gan",
                }
            ],
        }),
        encoding="utf-8",
    )

    rows, prefixes = _read_gbm_predictions(report_path)

    assert list(rows) == [("delbot/test/session.txt", 0.5)]
    assert prefixes == [0.5]
