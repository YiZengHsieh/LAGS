"""Feature extractors and classifiers for the 20 comparison algorithms."""
import numpy as np
from scipy import signal, stats

# ---------------------------------------------------------------- gait events
def gait_events(f, fs, thr=0.1):
    """Heel strikes / toe-offs from a normalised force channel (threshold crossing)."""
    on = f > thr
    hs = np.where(~on[:-1] & on[1:])[0] + 1
    to = np.where(on[:-1] & ~on[1:])[0] + 1
    return hs, to


def stride_params(f, fs):
    hs, to = gait_events(f, fs)
    if len(hs) < 4:
        return np.full(3, np.nan), np.array([])
    stride = np.diff(hs) / fs
    stance = []
    for a, b in zip(hs[:-1], hs[1:]):
        t = to[(to > a) & (to < b)]
        stance.append((t[0] - a) / fs if len(t) else np.nan)
    stance = np.array(stance)
    keep = (stride > 0.5) & (stride < 2.5)
    stride, stance = stride[keep], stance[keep]
    swing = stride - stance
    return np.array([np.nanmean(stride), np.nanmean(stance), np.nanmean(swing)]), stride


def dfa_alpha(x, scales=(4, 6, 8, 12, 16, 24, 32)):
    x = np.asarray(x, float)
    if len(x) < 40:
        return np.nan
    y = np.cumsum(x - x.mean())
    F = []
    sc = [s for s in scales if s < len(x) // 4]
    for s in sc:
        n = len(y) // s
        seg = y[: n * s].reshape(n, s)
        t = np.arange(s)
        res = []
        for r in seg:
            p = np.polyfit(t, r, 1)
            res.append(np.mean((r - np.polyval(p, t)) ** 2))
        F.append(np.sqrt(np.mean(res)))
    return np.polyfit(np.log(sc), np.log(F), 1)[0]


def gt_features(rec):
    """Spatio-temporal gait features (stride, stance, swing, variability, asymmetry, DFA)."""
    X, fs = rec["X"], rec["fs"]
    if fs is None:
        s = X[:, 0]
        return np.array([s.mean(), s.std(), s.std() / s.mean(), dfa_alpha(s),
                         np.mean(np.abs(np.diff(s))), stats.skew(s), stats.kurtosis(s)])
    out = []
    strides = []
    for ch in (0, 1):
        m, st = stride_params(X[:, ch], fs)
        strides.append(st)
        out += list(m)
        out += [np.std(st) if len(st) else np.nan,
                np.std(st) / np.mean(st) if len(st) else np.nan,
                dfa_alpha(st) if len(st) else np.nan,
                np.percentile(X[:, ch], 95)]
    a = np.array(out)
    asym = np.abs(a[0:3] - a[7:10]) / (a[0:3] + a[7:10] + 1e-9)
    return np.concatenate([a, asym])


def moment_features(rec):
    X = rec["X"]
    D = np.diff(X, axis=0)
    f = []
    for M in (X, D):
        f += [M.mean(0), M.std(0), stats.skew(M, axis=0), stats.kurtosis(M, axis=0),
              np.percentile(M, 10, axis=0), np.percentile(M, 90, axis=0)]
    return np.concatenate(f)


def psd_features(rec):
    X, fs = rec["X"], rec["fs"]
    if fs is None:
        f, P = signal.periodogram(X[:, 0] - X[:, 0].mean())
        edges = np.linspace(0, 0.5, 9)
    else:
        f, P = signal.welch(X, fs=fs, nperseg=int(4 * fs), axis=0)
        edges = np.arange(0, 10.5, 0.5)
        P = P if P.ndim == 2 else P[:, None]
    if P.ndim == 1:
        P = P[:, None]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (f >= a) & (f < b)
        out.append(np.log(P[m].sum(0) + 1e-12))
    return np.concatenate(out)


def haar_features(rec, levels=7):
    X = rec["X"]
    out = []
    for c in range(X.shape[1]):
        a = X[:, c].copy()
        for _ in range(levels):
            if len(a) < 4:
                out += [0.0, 0.0]
                continue
            n = len(a) // 2 * 2
            d = (a[:n:2] - a[1:n:2]) / np.sqrt(2)
            a = (a[:n:2] + a[1:n:2]) / np.sqrt(2)
            out += [np.log(np.mean(d ** 2) + 1e-12), np.log(np.std(np.abs(d)) + 1e-12)]
        out.append(np.log(np.mean(a ** 2) + 1e-12))
    return np.array(out)


def sampen(x, m=2, r=0.2):
    x = np.asarray(x, float)
    x = (x - x.mean()) / (x.std() + 1e-12)
    N = len(x)
    def count(mm):
        E = np.lib.stride_tricks.sliding_window_view(x, mm)[: N - m]
        c = 0
        for i in range(len(E) - 1):
            c += np.sum(np.max(np.abs(E[i + 1:] - E[i]), axis=1) <= r)
        return c
    B, A = count(m), count(m + 1)
    return -np.log((A + 1e-12) / (B + 1e-12))


def mse_features(rec, scales=(1, 2, 3, 4, 5)):
    X, fs = rec["X"], rec["fs"]
    if fs is None:
        series = [X[:, 0]]
    else:
        q = int(fs // 10)          # 10 Hz force for tractable entropy
        Y = X[: (len(X) // q) * q].reshape(-1, q, X.shape[1]).mean(1)[:1500]
        series = [Y[:, 0], Y[:, 1]]
    out = []
    for s in series:
        for k in scales:
            n = len(s) // k
            out.append(sampen(s[: n * k].reshape(n, k).mean(1)))
    return np.nan_to_num(np.array(out), nan=0.0, posinf=5.0, neginf=0.0)


def frac_features(rec):
    X, fs = rec["X"], rec["fs"]
    if fs is None:
        s = X[:, 0]
        return np.array([dfa_alpha(s), s.std() / s.mean(), dfa_alpha(np.abs(np.diff(s)))])
    out = []
    for ch in (0, 1):
        _, st = stride_params(X[:, ch], fs)
        out += [dfa_alpha(st) if len(st) > 40 else np.nan, np.std(st) / np.mean(st) if len(st) else np.nan]
    return np.array(out)


def c22_features(rec):
    import pycatch22
    X, fs = rec["X"], rec["fs"]
    out = []
    for c in range(X.shape[1]):
        x = X[:, c]
        if fs is not None:
            q = int(fs // 20)
            x = x[: (len(x) // q) * q].reshape(-1, q).mean(1)
        out += pycatch22.catch22_all(list(map(float, x)))["values"]
    return np.array(out)


class Rocket:
    """ROCKET (Dempster et al. 2020): random dilated kernels, PPV + max pooling."""
    def __init__(self, n_kernels=1000, seed=0):
        self.n, self.seed = n_kernels, seed

    def fit(self, L, c):
        rng = np.random.default_rng(self.seed)
        self.k = []
        for _ in range(self.n):
            ln = rng.choice([7, 9, 11])
            w = rng.normal(size=ln); w -= w.mean()
            b = rng.uniform(-1, 1)
            A = np.log2((L - 1) / (ln - 1))
            dil = int(2 ** rng.uniform(0, A))
            ch = rng.integers(0, c)
            self.k.append((w, b, dil, ch))
        return self

    def transform_one(self, x):
        f = []
        for w, b, dil, ch in self.k:
            ln = len(w)
            idx = np.arange(ln) * dil
            span = idx[-1]
            if span >= len(x):
                f += [0.0, 0.0]; continue
            V = np.lib.stride_tricks.sliding_window_view(x[:, ch], span + 1)[:, idx]
            o = V @ w + b
            f += [np.mean(o > 0), o.max()]
        return np.array(f)


def rocket_input(rec, L=1000):
    X, fs = rec["X"], rec["fs"]
    if fs is not None:
        q = int(fs // 25)
        X = X[: (len(X) // q) * q].reshape(-1, q, X.shape[1]).mean(1)
    X = X[:L]
    if len(X) < L:
        X = np.vstack([X, np.repeat(X[-1:], L - len(X), 0)])
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def cov_input(rec, lags=(0, 5, 10)):
    X, fs = rec["X"], rec["fs"]
    if fs is not None:
        q = int(fs // 25)
        X = X[: (len(X) // q) * q].reshape(-1, q, X.shape[1]).mean(1)
        lags = (0, 3, 6)
    else:
        lags = (0, 1, 2, 3)
    m = max(lags)
    E = np.hstack([X[m - l: len(X) - l] for l in lags])
    E = (E - E.mean(0))
    C = E.T @ E / len(E)
    return C + 1e-6 * np.trace(C) / C.shape[0] * np.eye(C.shape[0])


def cycle_input(rec, n=100):
    """Mean gait-cycle waveform (time-normalised, heel strike to heel strike)."""
    X, fs = rec["X"], rec["fs"]
    if fs is None:
        return None
    hs, _ = gait_events(X[:, 0], fs)
    cyc = []
    for a, b in zip(hs[:-1], hs[1:]):
        if 0.5 * fs < b - a < 2.5 * fs:
            seg = X[a:b]
            t = np.linspace(0, len(seg) - 1, n)
            cyc.append(np.stack([np.interp(t, np.arange(len(seg)), seg[:, c]) for c in range(X.shape[1])], 1))
    if not cyc:
        return np.zeros(n * X.shape[1])
    return np.mean(cyc, 0).ravel()
