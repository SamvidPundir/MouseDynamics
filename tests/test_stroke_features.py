import numpy as np

from scripts.stroke_features import (STROKE_FEATURE_DIM, causal_stroke_features,
                                   lognormal_moment_fit, reconstruct_xy_t)
from mope.features import build_causal_trajectory


def _trajectory(seed=0, n=300):
    rng = np.random.default_rng(seed)
    dt = rng.uniform(8, 25, n)
    dt[::40] += 150  # pauses split strokes
    t = np.cumsum(dt)
    phase = np.linspace(0, 6 * np.pi, n)
    x = 300 + 200 * np.sin(phase) + rng.normal(0, 1, n)
    y = 300 + 120 * np.cos(1.3 * phase) + rng.normal(0, 1, n)
    return build_causal_trajectory("s", x, y, t), x, y, t


def test_reconstruction_matches_relative_coordinates():
    tr, x, y, t = _trajectory()
    rx, ry, rt = reconstruct_xy_t(tr.features, tr.elapsed_seconds)
    np.testing.assert_allclose(rx, x - x[0], atol=1e-2)
    np.testing.assert_allclose(ry, y - y[0], atol=1e-2)
    np.testing.assert_allclose(rt, (t - t[0]) / 1000.0, atol=1e-6)


def test_stroke_features_are_causal():
    tr, x, y, t = _trajectory()
    full = causal_stroke_features(tr.features, tr.elapsed_seconds)
    assert full.shape == (len(t), STROKE_FEATURE_DIM) and np.isfinite(full).all()
    cut = 180
    x2, y2 = x.copy(), y.copy()
    x2[cut:] += np.random.default_rng(9).normal(0, 40, len(x) - cut)
    y2[cut:] -= 25
    tr2 = build_causal_trajectory("s", x2, y2, t)
    perturbed = causal_stroke_features(tr2.features, tr2.elapsed_seconds)
    np.testing.assert_allclose(full[:cut], perturbed[:cut], atol=1e-5)
    assert full[:, 0].max() == 1.0  # some strokes completed


def test_lognormal_fit_recovers_sigma():
    tau = np.linspace(0.01, 0.6, 60)
    mu, sigma = np.log(0.15), 0.35
    v = 400 / (sigma * np.sqrt(2 * np.pi) * tau) * np.exp(-(np.log(tau) - mu) ** 2 / (2 * sigma ** 2))
    fit_mu, fit_sigma, error = lognormal_moment_fit(tau, v)
    assert abs(fit_sigma - sigma) < 0.05 and abs(fit_mu - mu) < 0.05 and error < 0.1
    _, _, flat_error = lognormal_moment_fit(tau, np.full_like(tau, 300.0))
    assert flat_error > error  # constant-speed (bot-like) profile fits worse
