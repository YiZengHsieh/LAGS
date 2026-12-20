"""Compute and cache every feature family for every record of a dataset."""
import numpy as np
from joblib import Parallel, delayed
from . import baselines as B
from .features import lags_features


def _one(rec, rocket):
    out = {
        "gt": B.gt_features(rec), "mom": B.moment_features(rec), "psd": B.psd_features(rec),
        "dwt": B.haar_features(rec), "mse": B.mse_features(rec), "frac": B.frac_features(rec),
        "c22": B.c22_features(rec), "cov": B.cov_input(rec), "lags": lags_features(rec),
        "rocket": rocket.transform_one(B.rocket_input(rec)),
    }
    cyc = B.cycle_input(rec)
    if cyc is not None:
        out["cyc"] = cyc
    return out


def build_cache(recs, n_jobs=4):
    c = recs[0]["X"].shape[1]
    rocket = B.Rocket(1000, seed=0).fit(1000, c)
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(r, rocket) for r in recs)
    cache = {k: np.stack([r[k] for r in res]) for k in res[0]}
    return cache
