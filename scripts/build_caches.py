"""Compute feature caches for all datasets -> results/cache_<name>.npz (+ meta json)."""
import os, sys, json, time, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lags.data import load_gaitpdb, load_gaitndd, load_gaitmat
from lags.cache import build_cache

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(OUT, exist_ok=True)
for name, fn in [("gaitpdb", lambda: load_gaitpdb(f"{DATA}/gaitpdb")),
                 ("gaitndd", lambda: load_gaitndd(f"{DATA}/gaitndd")),
                 ("gaitmat", lambda: load_gaitmat(f"{DATA}/gaitmat"))]:
    t = time.time()
    recs = fn()
    cache = build_cache(recs)
    meta = [dict(subject=r["subject"], label=int(r["label"]), group=r["group"],
                 meta={k: (v if not isinstance(v, float) or np.isfinite(v) else None) for k, v in r["meta"].items()})
            for r in recs]
    with open(f"{OUT}/cache_{name}.pkl", "wb") as f:
        pickle.dump(dict(cache=cache, meta=meta), f)
    print(name, len(recs), {k: v.shape for k, v in cache.items()}, f"{time.time()-t:.1f}s", flush=True)
