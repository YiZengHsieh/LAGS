"""Truncated path signatures (depth <= 4) of piecewise-linear paths, in NumPy.

For a piecewise-linear path with increments D_1..D_n, Chen's identity gives
    S(X) = exp(D_1) (x) exp(D_2) (x) ... (x) exp(D_n),
with exp(D) = (1, D, D^2/2!, D^3/3!, D^4/4!).  We evaluate the product with running
(cumulative) lower levels, which is exact (no discretisation error) for linear pieces.
"""
import numpy as np


def sig_dim(d, depth):
    return sum(d ** k for k in range(1, depth + 1))


def signature(path, depth=3):
    """Signature of one path (T x d) truncated at `depth` (1..4); returns a flat vector."""
    X = np.asarray(path, dtype=np.float64)
    D = np.diff(X, axis=0)                      # (n, d) increments
    n, d = D.shape
    out = []
    # level 1
    S1c = np.cumsum(D, axis=0)                  # S1 after k pieces
    S1p = np.vstack([np.zeros((1, d)), S1c[:-1]])  # S1 before piece k
    S1 = S1c[-1]
    out.append(S1)
    if depth >= 2:
        # increment of level 2 at piece k: S1p (x) D + D(x)D/2
        inc2 = np.einsum('ki,kj->kij', S1p, D) + 0.5 * np.einsum('ki,kj->kij', D, D)
        S2c = np.cumsum(inc2, axis=0)
        S2p = np.concatenate([np.zeros((1, d, d)), S2c[:-1]], axis=0)
        out.append(S2c[-1].ravel())
    if depth >= 3:
        DD = np.einsum('ki,kj->kij', D, D)
        inc3 = (np.einsum('kij,kl->kijl', S2p, D)
                + 0.5 * np.einsum('ki,kjl->kijl', S1p, DD)
                + np.einsum('kij,kl->kijl', DD, D) / 6.0)
        S3c = np.cumsum(inc3, axis=0)
        S3p = np.concatenate([np.zeros((1, d, d, d)), S3c[:-1]], axis=0)
        out.append(S3c[-1].ravel())
    if depth >= 4:
        DDD = np.einsum('kij,kl->kijl', DD, D)
        inc4 = (np.einsum('kijl,km->kijlm', S3p, D)
                + 0.5 * np.einsum('kij,klm->kijlm', S2p, DD)
                + np.einsum('ki,kjlm->kijlm', S1p, DDD) / 6.0
                + np.einsum('kijl,km->kijlm', DDD, D) / 24.0)
        out.append(inc4.sum(axis=0).ravel())
    if depth > 4 or depth < 1:
        raise ValueError("depth must be 1..4")
    return np.concatenate(out)


def levy_area(path):
    """Lévy-area matrix A_ij = (S2_ij - S2_ji)/2 = (1/2) int (x_i dx_j - x_j dx_i)."""
    X = np.asarray(path, dtype=np.float64)
    d = X.shape[1]
    s = signature(X, depth=2)
    S2 = s[d:].reshape(d, d)
    return 0.5 * (S2 - S2.T)


def levy_upper(path):
    """Upper-triangular Lévy areas as a vector of length d(d-1)/2."""
    A = levy_area(path)
    iu = np.triu_indices(A.shape[0], 1)
    return A[iu]


def chen_concat(s_a, s_b, d, depth):
    """Tensor product of two truncated signatures (Chen's identity), for tests."""
    def split(s):
        lv, i = [np.ones(())], 0
        for k in range(1, depth + 1):
            lv.append(s[i:i + d ** k].reshape((d,) * k)); i += d ** k
        return lv
    a, b = split(s_a), split(s_b)
    out = []
    for k in range(1, depth + 1):
        acc = np.zeros((d,) * k)
        for j in range(0, k + 1):
            acc = acc + np.multiply.outer(a[j], b[k - j]) if j not in (0, k) else acc + (b[k] if j == 0 else a[k])
        out.append(acc.ravel())
    return np.concatenate(out)
