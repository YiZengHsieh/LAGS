"""LAGS feature map: cycle-anchored multiscale expected signatures + signature variability.

For each scale k the record is cut into windows spanning k gait cycles, anchored at
successive heel strikes (or fixed windows of w seconds, or w strides for interval series).  Each window becomes the
augmented path  P(t) = [t, x_1..x_c, x_1(t-tau)..x_m(t-tau)]  (time channel +
signals + delayed copies of the first m channels).  We compute the depth-N signature
of every window, average over windows (an estimate of the expected signature, followed by
a signed k-th root for level-k terms) and add the log across-window standard deviation of
the level-1/2 terms (which contain the Lévy areas), measuring how stable cadence and
inter-limb coordination are from one window to the next.
"""
import numpy as np
from .signature import signature, levy_upper, sig_dim


def augment(Xw, tau, n_delay, time_channel=True):
    """Build the augmented path for one window (Xw: L x c, tau in samples)."""
    L = Xw.shape[0]
    cols = []
    base = Xw[tau:] if tau > 0 else Xw
    if time_channel:
        cols.append(np.linspace(0.0, 1.0, base.shape[0])[:, None])
    cols.append(base)
    if tau > 0 and n_delay > 0:
        cols.append(Xw[:L - tau, :n_delay])
    return np.hstack(cols)


def _levels(d, depth):
    """Per-coordinate signature level k, used for the signed k-th root normalisation."""
    return np.concatenate([np.full(d ** k, k) for k in range(1, depth + 1)])


def windows(X, win, hop):
    T = X.shape[0]
    if T <= win:
        return [X]
    return [X[s:s + win] for s in range(0, T - win + 1, hop)]


def cycle_windows(X, fs, k, thr=0.1):
    """Windows anchored at successive heel strikes of channel 0, spanning k gait cycles."""
    on = X[:, 0] > thr
    hs = np.where(~on[:-1] & on[1:])[0] + 1
    if len(hs) > 2:
        d = np.diff(hs)
        ok = (d > 0.5 * fs) & (d < 2.5 * fs)
    out = []
    for i in range(0, len(hs) - k):
        a, b = hs[i], hs[i + k]
        if np.all(ok[i:i + k]):
            out.append(X[a:b + 1])
    return out


def lags_features(rec, scales=(1, 2, 4), depth=2, tau_sec=0.25, n_delay=2,
                  ds_hz=50.0, time_channel=True, levy_var=True,
                  stride_scales=(16, 32, 64), stride_tau=1, anchor="cycle", time_mode="seconds",
                  signed_root=True, var_mode="sig2"):
    """Return the LAGS feature vector of one record (dict from lags.data)."""
    X, fs = rec["X"], rec["fs"]
    feats = []
    if fs is None:                       # stride-interval series: windows in strides
        sc = [(int(s), int(s) // 2) for s in stride_scales]
        tau = stride_tau
        nd = X.shape[1] if n_delay > 0 else 0
    else:
        q = max(1, int(round(fs / ds_hz)))
        X = X[: (X.shape[0] // q) * q].reshape(-1, q, X.shape[1]).mean(1)
        f2 = fs / q
        tau = int(round(tau_sec * f2))
        nd = n_delay
        if anchor == "cycle":
            sc = [("cyc", k) for k in scales]
        else:
            sc = [(int(s * f2), int(s * f2) // 2) for s in scales]
    for win, hop in sc:
        S, A = [], []
        if win == "cyc":
            W = cycle_windows(X, f2, hop)
            if not W:
                W = windows(X, int(2 * f2), int(f2))
        else:
            W = windows(X, win, hop)
        for Xw in W:
            P = augment(Xw, tau, nd, time_channel)
            if time_channel and time_mode == "seconds" and fs is not None:
                P[:, 0] = np.arange(P.shape[0]) / f2
            elif time_channel and time_mode == "seconds" and fs is None:
                P[:, 0] = np.concatenate([[0.0], np.cumsum(P[1:, 1])])
            S.append(signature(P, depth))
            if levy_var:
                if var_mode == "levy":
                    A.append(levy_upper(P))
                else:   # levels 1-2 of the window signature (includes the Lévy areas)
                    d = P.shape[1]
                    A.append(S[-1][: d + d * d])
        S = np.asarray(S)
        m = S.mean(0)
        feats.append(np.sign(m) * np.abs(m) ** (1.0 / _levels(P.shape[1], depth)) if signed_root else m)
        if levy_var:
            A = np.asarray(A)
            sd = A.std(0) if len(A) > 1 else np.zeros(A.shape[1])
            feats.append(np.log(sd + 1e-6))
    return np.concatenate(feats)


def feature_names(c, scales=(1, 2, 4), depth=2, n_delay=2, time_channel=True, levy_var=True,
                  labels=None, var_mode="sig2"):
    """Human-readable names for the LAGS vector (used for interpretability figures)."""
    if labels is None:
        labels = [f"x{i+1}" for i in range(c)]
    ch = (["t"] if time_channel else []) + list(labels) + [l + "'" for l in labels[:n_delay]]
    d = len(ch)
    names = []
    for s in scales:
        for k in range(1, depth + 1):
            for idx in np.ndindex(*(d,) * k):
                names.append(f"k{s}:S(" + ",".join(ch[i] for i in idx) + ")")
        if levy_var:
            if var_mode == "levy":
                for i in range(d):
                    for j in range(i + 1, d):
                        names.append(f"k{s}:sdA({ch[i]},{ch[j]})")
            else:
                for k in (1, 2):
                    for idx in np.ndindex(*(d,) * k):
                        names.append(f"k{s}:sdS(" + ",".join(ch[i] for i in idx) + ")")
    return names


def path_dim(c, n_delay=2, time_channel=True):
    return c + int(time_channel) + n_delay
