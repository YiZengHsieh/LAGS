import numpy as np
from lags.signature import signature, levy_area, chen_concat, sig_dim
from lags.features import lags_features, feature_names


def test_chen_identity():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3)).cumsum(0)
    for depth in (2, 3, 4):
        s = signature(X, depth)
        joined = chen_concat(signature(X[:15], depth), signature(X[14:], depth), 3, depth)
        assert np.allclose(s, joined, atol=1e-8 * np.abs(s).max())


def test_level1_is_increment_and_dim():
    X = np.random.default_rng(2).normal(size=(30, 4))
    s = signature(X, 3)
    assert s.shape == (sig_dim(4, 3),)
    assert np.allclose(s[:4], X[-1] - X[0])


def test_symmetric_part_level2():
    X = np.random.default_rng(3).normal(size=(25, 3))
    S2 = signature(X, 2)[3:].reshape(3, 3)
    dx = X[-1] - X[0]
    assert np.allclose(S2 + S2.T, np.outer(dx, dx))   # shuffle identity


def test_levy_area_circle():
    t = np.linspace(0, 2 * np.pi, 4001)
    A = levy_area(np.c_[np.cos(t), np.sin(t)])
    assert abs(A[0, 1] - np.pi) < 1e-5


def test_reparametrisation_invariance():
    t = np.linspace(0, 1, 200)
    X = np.c_[np.sin(3 * t), t ** 2]
    u = t ** 2   # monotone reparametrisation, resampled finely
    Y = np.c_[np.sin(3 * u), u ** 2]
    assert np.allclose(signature(X, 3), signature(Y, 3), atol=2e-3)


def test_lags_feature_shape():
    fs = 100.0
    t = np.arange(0, 60, 1 / fs)
    fl = np.clip(np.sin(2 * np.pi * t), 0, None)
    fr = np.clip(np.sin(2 * np.pi * t + np.pi), 0, None)
    X = np.c_[fl, fr, 0.3 * fl, 0.3 * fr]
    f = lags_features(dict(X=X, fs=fs))
    assert f.shape == (len(feature_names(4)),)
    assert np.all(np.isfinite(f))
