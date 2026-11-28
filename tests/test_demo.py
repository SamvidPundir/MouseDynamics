import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

from demo.bots import BOT_TYPES, TICK_MS, generate
from demo.scorer import WINDOWS_S, clean_events, window_session
from demo.server import DemoState, make_handler


def test_clean_events_sorts_dedupes_and_drops_nonfinite():
    events = [[0, 0, 10.0], [1, 1, 10.5], [2, 2, 5.0], [3, 3, np.nan], [4, 4, 30.0]]
    out = clean_events(events)
    assert out[:, 2].tolist() == [5.0, 10.0, 30.0]
    assert np.all(np.diff(out[:, 2]) >= 1.0)


def test_window_session_uses_only_recent_events_and_requires_duration():
    t = np.arange(0, 3000, 16.0)
    events = np.column_stack([t, t * 2, t])
    session = window_session(events, t[-1], 1.0, "web", "s")
    assert session.source == "phase1"
    assert session.t_seconds[0] == 0.0
    assert session.t_seconds[-1] >= 1.0
    assert events[:, 2].min() < t[-1] - 1200  # older events existed but were excluded
    assert session.x[0] >= t[-1] - 1150
    assert window_session(events[-10:], t[-1], 1.0, "web", "s") is None  # too short
    assert window_session(events, t[-1], 1.0, "circle", "s").source.startswith("delbot:")


def test_bots_generate_valid_streams():
    for bot_type in BOT_TYPES:
        events = generate(bot_type, seconds=10, seed=3)
        assert events.shape[1] == 3
        assert np.all(np.diff(events[:, 2]) > 0)
        dt = np.diff(events[:, 2])
        moving = dt < 100  # exclude dwell gaps
        if bot_type == "human_timing":
            assert np.std(dt[moving]) > 1.0
        else:
            np.testing.assert_allclose(dt[moving], TICK_MS)


class _FakeScorer:
    models = ["gbm"]

    def score_latest(self, events, task="web"):
        return {"gbm": {"2": 0.9}}

    def sliding_scores(self, events, task="web", step_s=0.25, max_windows=400):
        values = np.linspace(0, 1, 101)
        return {"gbm": {f"{w:g}": values for w in WINDOWS_S}}


def _serve():
    state = DemoState(_FakeScorer())
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _post(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def test_server_score_and_calibrate():
    server, base = _serve()
    try:
        status = json.loads(urllib.request.urlopen(base + "/status").read())
        assert status["calibrated"] is False and status["thresholds"]["gbm"]["2"] == 0.5
        scored = _post(base + "/score", {"events": [[0, 0, 0]], "task": "web"})
        assert scored["scores"]["gbm"]["2"] == 0.9
        calibrated = _post(base + "/calibrate", {"events": [[0, 0, 0]], "task": "web"})
        assert calibrated["calibrated"] is True
        assert abs(calibrated["thresholds"]["gbm"]["2"] - 0.95) < 1e-9
        try:
            _post(base + "/score", {"events": [], "task": "spreadsheet"})
        except urllib.error.HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("invalid task accepted")
    finally:
        server.shutdown()
