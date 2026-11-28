"""Live mouse-bot detection demo server (standard library only).

    python demo/server.py            # then open http://127.0.0.1:8765

Endpoints
  GET  /            demo page (demo/static/)
  GET  /status      loaded models and current thresholds
  POST /score       {"events": [[x, y, t_ms], ...], "task": "web"}  -> p(bot) per model/window
  POST /calibrate   {"events": [...], "task": "web"}  -> per-site thresholds (95th pct of human windows)
  POST /record      {"label": "human", "events": [...]}  -> saved to demo/recordings/ (demo only)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.scorer import WINDOWS_S, DemoScorer  # noqa: E402

DEFAULT_THRESHOLD = 0.5
CALIBRATION_QUANTILE = 0.95
MAX_EVENTS = 200_000


class DemoState:
    def __init__(self, scorer: DemoScorer):
        self.scorer = scorer
        self.lock = threading.Lock()
        self.thresholds = {m: {f"{w:g}": DEFAULT_THRESHOLD for w in WINDOWS_S} for m in scorer.models}
        self.calibrated = False

    def status(self) -> dict:
        return {
            "models": self.scorer.models,
            "windows": [f"{w:g}" for w in WINDOWS_S],
            "thresholds": self.thresholds,
            "calibrated": self.calibrated,
            "default_threshold": DEFAULT_THRESHOLD,
        }


def make_handler(state: DemoState):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(DEMO_DIR / "static"), **kwargs)

        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > 50_000_000:
                raise ValueError("Missing or oversized request body")
            payload = json.loads(self.rfile.read(length))
            events = payload.get("events", [])
            if not isinstance(events, list) or len(events) > MAX_EVENTS:
                raise ValueError("events must be a list of [x, y, t_ms]")
            if payload.get("task", "web") not in ("web", "circle"):
                raise ValueError("task must be 'web' or 'circle'")
            return payload

        def do_GET(self):
            if self.path == "/status":
                return self._json(state.status())
            return super().do_GET()

        def do_POST(self):
            try:
                payload = self._body()
                if self.path == "/score":
                    started = time.perf_counter()
                    with state.lock:
                        scores = state.scorer.score_latest(payload["events"], payload.get("task", "web"))
                    return self._json({
                        "scores": scores,
                        "thresholds": state.thresholds,
                        "calibrated": state.calibrated,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    })
                if self.path == "/calibrate":
                    with state.lock:
                        scores = state.scorer.sliding_scores(payload["events"], payload.get("task", "web"))
                    counts = {}
                    for model, by_window in scores.items():
                        for window, values in by_window.items():
                            counts.setdefault(model, {})[window] = int(len(values))
                            if len(values) >= 20:
                                state.thresholds[model][window] = float(
                                    np.quantile(values, CALIBRATION_QUANTILE))
                    state.calibrated = True
                    return self._json({**state.status(), "windows_used": counts})
                if self.path == "/reset_calibration":
                    state.thresholds = DemoState(state.scorer).thresholds
                    state.calibrated = False
                    return self._json(state.status())
                if self.path == "/record":
                    label = payload.get("label")
                    if label not in ("human", "bot"):
                        raise ValueError("label must be 'human' or 'bot'")
                    out_dir = DEMO_DIR / "recordings"
                    out_dir.mkdir(exist_ok=True)
                    path = out_dir / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}.json"
                    path.write_text(json.dumps({"label": label, "task": payload.get("task", "web"),
                                                "events": payload["events"]}), encoding="utf-8")
                    return self._json({"saved": path.name, "events": len(payload["events"])})
                return self._json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gbm_dir", type=Path, default=PROJECT_ROOT / "checkpoints/multitask_gbm_seed_0")
    parser.add_argument("--mimnet", type=Path,
                        default=PROJECT_ROOT / "checkpoints/multitask_mimnet_seed_0/best_model.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    print("Loading models...", flush=True)
    scorer = DemoScorer(args.gbm_dir, args.mimnet)
    # Warm up so the first live request is fast.
    from demo.bots import generate

    scorer.score_latest(generate("linear", seconds=3, seed=0))
    state = DemoState(scorer)
    print(f"Models: {scorer.models}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Demo running at http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
