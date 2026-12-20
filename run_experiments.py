"""Run every experiment reported in the paper.  Usage:
    python run_experiments.py --data data --out results --stage {main,binary,cohort,reg,ablation,robust,clf,runtime,interp,all}
All numbers, tables and figures in the paper are produced from the JSON files written here.
"""
import os, sys, json, time, pickle, argparse, warnings
import numpy as np
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from lags.data import load_gaitpdb, load_gaitndd, load_gaitmat
from lags.features import lags_features, feature_names
from lags.models import build, build_reg, METHODS, REG_METHODS, lr, svm, rf
from lags.evaluate import splits, cv_predict, cv_regress, metrics, reg_metrics
from lags.cache import build_cache
from lags import baselines as B

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
ap.add_argument("--stage", default="all"); ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--jobs", type=int, default=4)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)


def load_cache(name):
    with open(f"{A.out}/cache_{name}.pkl", "rb") as f:
        return pickle.load(f)


def save(name, obj):
    with open(f"{A.out}/{name}.json", "w") as f:
        json.dump(obj, f, indent=1, default=float)


def methods_for(cache):
    return [m for m in METHODS if build(m)[0] in cache]


def run_cls(method, cache, y, scheme, reps):
    key, mk = build(method)
    X = cache[key]
    out, P0 = [], None
    t = time.time()
    for r in range(reps):
        P = cv_predict(mk, X, y, splits(y, scheme, r))
        if r == 0:
            P0 = P.tolist()
        out.append(metrics(y, P))
    return method, dict(reps=out, mean={k: float(np.nanmean([o[k] for o in out])) for k in out[0]},
                        std={k: float(np.nanstd([o[k] for o in out])) for k in out[0]}, P0=P0,
                        sec=time.time() - t)


def stage_main():
    res = {}
    for ds, scheme in [("gaitpdb", "10-fold"), ("gaitndd", "5-fold"), ("gaitmat", "5-fold")]:
        d = load_cache(ds)
        y = np.array([m["label"] for m in d["meta"]])
        keep = y >= 0
        cache = {k: v[keep] for k, v in d["cache"].items()}
        yk = y[keep]
        out = Parallel(A.jobs)(delayed(run_cls)(m, cache, yk, scheme, A.reps) for m in methods_for(cache))
        res[ds] = dict(out); res[ds]["_y"] = yk.tolist()
        print(ds, {m: round(v["mean"]["bacc"], 3) for m, v in out}, flush=True)
    save("main", res)


def stage_binary():
    d = load_cache("gaitndd")
    y = np.array([m["label"] for m in d["meta"]])
    res = {}
    for c, nm in [(1, "ALS"), (2, "HD"), (3, "PD")]:
        idx = (y == 0) | (y == c)
        cache = {k: v[idx] for k, v in d["cache"].items()}
        yb = (y[idx] == c).astype(int)
        out = Parallel(A.jobs)(delayed(run_cls)(m, cache, yb, "5-fold", A.reps) for m in methods_for(cache))
        res[nm] = {m: v for m, v in out}
        print(nm, {m: round(v["mean"]["auc"], 3) for m, v in out}, flush=True)
    save("binary", res)


def cohort_one(method, cache, y, study):
    key, mk = build(method)
    X = cache[key]
    out = {}
    for s in ["Ga", "Ju", "Si"]:
        te = np.where(study == s)[0]; tr = np.where(study != s)[0]
        P = cv_predict(mk, X, y, [(tr, te)])
        out[s] = metrics(y[te], P[te])
    out["mean"] = {k: float(np.mean([out[s][k] for s in ["Ga", "Ju", "Si"]])) for k in out["Ga"]}
    return method, out


def stage_cohort():
    d = load_cache("gaitpdb")
    y = np.array([m["label"] for m in d["meta"]]); study = np.array([m["group"] for m in d["meta"]])
    out = Parallel(A.jobs)(delayed(cohort_one)(m, d["cache"], y, study) for m in methods_for(d["cache"]))
    save("cohort", dict(out))
    print({m: round(v["mean"]["bacc"], 3) for m, v in out}, flush=True)


def reg_one(method, cache, t, reps):
    key, mk = build_reg(method)
    X = cache[key]
    out, yh0 = [], None
    for r in range(reps):
        f = list(KFold(5, shuffle=True, random_state=r).split(X))
        yh = cv_regress(mk, X, t, f)
        if r == 0:
            yh0 = yh.tolist()
        out.append(reg_metrics(t, yh))
    return method, dict(reps=out, mean={k: float(np.mean([o[k] for o in out])) for k in out[0]},
                        std={k: float(np.std([o[k] for o in out])) for k in out[0]}, yh0=yh0)


def stage_reg():
    res = {}
    d = load_cache("gaitpdb")
    for target in ["updrs", "hy"]:
        v = np.array([m["meta"].get(target) if m["meta"].get(target) is not None else np.nan for m in d["meta"]], float)
        lab = np.array([m["label"] for m in d["meta"]])
        idx = np.where((lab == 1) & np.isfinite(v) & (v > 0))[0]
        cache = {k: x[idx] for k, x in d["cache"].items()}
        ms = [m for m in REG_METHODS if build_reg(m)[0] in cache]
        out = Parallel(A.jobs)(delayed(reg_one)(m, cache, v[idx], A.reps) for m in ms)
        res[f"gaitpdb_{target}"] = dict(out); res[f"gaitpdb_{target}"]["_y"] = v[idx].tolist()
        print(target, len(idx), {m: round(o["mean"]["r"], 3) for m, o in out}, flush=True)
    d = load_cache("gaitmat")
    age = np.array([m["meta"]["age_m"] for m in d["meta"]], float)
    ms = [m for m in REG_METHODS if build_reg(m)[0] in d["cache"]]
    out = Parallel(A.jobs)(delayed(reg_one)(m, d["cache"], age, A.reps) for m in ms)
    res["gaitmat_age"] = dict(out); res["gaitmat_age"]["_y"] = age.tolist()
    print("age", {m: round(o["mean"]["mae"], 2) for m, o in out}, flush=True)
    save("reg", res)


ABL = {
    "LAGS (default)": {},
    "depth 1": dict(depth=1), "depth 3": dict(depth=3),
    "no time channel": dict(time_channel=False), "no delay channels": dict(n_delay=0),
    "no variability term": dict(levy_var=False), "Levy-only variability": dict(var_mode="levy"),
    "no signed root": dict(signed_root=False), "unit-time windows": dict(time_mode="unit"),
    "fixed windows (2.5/5/10 s)": dict(anchor="fixed", scales=(2.5, 5.0, 10.0)),
    "single scale k=1": dict(scales=(1,)), "single scale k=4": dict(scales=(4,)),
    "scales 1,2,4,8": dict(scales=(1, 2, 4, 8)),
    "tau = 0.1 s": dict(tau_sec=0.1), "tau = 0.5 s": dict(tau_sec=0.5),
}


def abl_one(name, cfg, recs, ds, reps):
    X = np.stack([lags_features(r, **cfg) for r in recs])
    if ds == "gaitmat":
        t = np.array([r["age"] for r in recs], float)
        out = []
        for rr in range(reps):
            yh = cv_regress(build_reg("LAGS (ours)")[1], X, t, list(KFold(5, shuffle=True, random_state=rr).split(X)))
            out.append(reg_metrics(t, yh))
        return name, dict(dim=X.shape[1], mean={k: float(np.mean([o[k] for o in out])) for k in out[0]},
                          std={k: float(np.std([o[k] for o in out])) for k in out[0]})
    y = np.array([r["label"] for r in recs])
    out = [metrics(y, cv_predict(lr, X, y, splits(y, "10-fold" if ds == "gaitpdb" else "5-fold", rr))) for rr in range(reps)]
    return name, dict(dim=X.shape[1], mean={k: float(np.mean([o[k] for o in out])) for k in out[0]},
                      std={k: float(np.std([o[k] for o in out])) for k in out[0]})


def loaders():
    return {"gaitpdb": load_gaitpdb(f"{A.data}/gaitpdb"), "gaitndd": load_gaitndd(f"{A.data}/gaitndd"),
            "gaitmat": load_gaitmat(f"{A.data}/gaitmat")}


def stage_ablation():
    D = loaders()
    res = {}
    for ds, recs in D.items():
        cfgs = {k: v for k, v in ABL.items() if not (ds == "gaitmat" and ("fixed" in k or "tau" in k or "delay" in k or "scale" in k))}
        out = Parallel(A.jobs)(delayed(abl_one)(n, c, recs, ds, A.reps) for n, c in cfgs.items())
        res[ds] = dict(out)
        print(ds, {n: round(o["mean"].get("bacc", o["mean"].get("mae", 0)), 3) for n, o in out}, flush=True)
    save("ablation", res)


ROB_METHODS = ["GT-LR", "MOM-ET", "C22-RF", "ROCKET-Ridge", "COV-MDM", "CYC-MLP", "LAGS (ours)"]


def _perturb(recs, seconds=None, snr=None, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for r in recs:
        X = r["X"].copy()
        if seconds is not None:
            X = X[: int(seconds * r["fs"])]
        if snr is not None:
            p = np.mean(X ** 2, 0)
            X = X + rng.normal(size=X.shape) * np.sqrt(p / 10 ** (snr / 10))
        q = dict(r); q["X"] = X; out.append(q)
    return out


def rob_one(cond, recs, y):
    cache = build_cache(recs, n_jobs=1)
    out = {}
    for m in ROB_METHODS:
        key, mk = build(m)
        rr = [metrics(y, cv_predict(mk, cache[key], y, splits(y, "10-fold", s))) for s in range(3)]
        out[m] = {k: float(np.mean([o[k] for o in rr])) for k in rr[0]}
    return cond, out


def stage_robust():
    recs = load_gaitpdb(f"{A.data}/gaitpdb")
    y = np.array([r["label"] for r in recs])
    conds = [("len", s, None) for s in (15, 30, 60, 90)] + [("snr", None, s) for s in (30, 20, 10, 5)]
    out = Parallel(A.jobs)(delayed(rob_one)(f"{c}:{s if s else n}", _perturb(recs, s, n), y) for c, s, n in conds)
    save("robust", dict(out))
    print(dict(out), flush=True)


def stage_clf():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier
    zoo = {"LR (default)": lr, "SVM-RBF": svm, "RF": rf,
           "ET": lambda: make_pipeline(StandardScaler(), ExtraTreesClassifier(300, random_state=0)),
           "kNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
           "sLDA": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))}
    res = {}
    for ds, sch in [("gaitpdb", "10-fold"), ("gaitndd", "5-fold")]:
        d = load_cache(ds); y = np.array([m["label"] for m in d["meta"]]); X = d["cache"]["lags"]
        def one(n):
            rr = [metrics(y, cv_predict(zoo[n], X, y, splits(y, sch, s))) for s in range(A.reps)]
            return n, {k: float(np.mean([o[k] for o in rr])) for k in rr[0]}
        res[ds] = dict(Parallel(A.jobs)(delayed(one)(n) for n in zoo))
        print(ds, res[ds], flush=True)
    save("clf", res)


def stage_runtime():
    recs = load_gaitpdb(f"{A.data}/gaitpdb")[:20]
    fams = {"GT": B.gt_features, "MOM": B.moment_features, "PSD": B.psd_features, "DWT": B.haar_features,
            "MSE": B.mse_features, "FRAC": B.frac_features, "C22": B.c22_features, "COV": B.cov_input,
            "CYC": B.cycle_input, "LAGS (d=2)": lags_features,
            "LAGS (d=3)": lambda r: lags_features(r, depth=3)}
    rk = B.Rocket(1000).fit(1000, 4)
    fams["ROCKET"] = lambda r: rk.transform_one(B.rocket_input(r))
    out = {}
    for n, f in fams.items():
        t = time.perf_counter()
        for r in recs:
            f(r)
        out[n] = (time.perf_counter() - t) / len(recs) * 1000.0
    out["_mean_duration_s"] = float(np.mean([r["X"].shape[0] / r["fs"] for r in recs]))
    save("runtime", out); print(out)


def stage_interp():
    recs = load_gaitpdb(f"{A.data}/gaitpdb")
    d = load_cache("gaitpdb")
    y = np.array([m["label"] for m in d["meta"]]); X = d["cache"]["lags"]
    names = feature_names(4, labels=["FL", "FR", "ML", "MR"])
    m = lr().fit(X, y)
    coef = m[-1].coef_[0]
    top = np.argsort(-np.abs(coef))[:15]
    # Lévy areas of one-cycle windows: (FL, FR) and (FL, FL') per subject
    from lags.features import cycle_windows, augment
    from lags.signature import levy_area
    la = []
    for r in recs:
        Xd = r["X"][: (len(r["X"]) // 2) * 2].reshape(-1, 2, 4).mean(1)
        W = cycle_windows(Xd, 50.0, 1)
        a = [levy_area(augment(w, 12, 2)) for w in W]
        if a:
            a = np.array(a)
            la.append([float(np.mean(a[:, 1, 2])), float(np.std(a[:, 1, 2])), float(np.mean(a[:, 1, 5])),
                       float(np.mean(a[:, 2, 6])), float(np.mean(a[:, 0, 1])), len(a)])
        else:
            la.append([np.nan] * 5 + [0])
    meta = [mm["meta"] for mm in d["meta"]]
    save("interp", dict(top=[(names[i], float(coef[i])) for i in top], C=float(np.ravel(m[-1].C_)[0]),
                        levy=la, y=y.tolist(), updrs=[mm.get("updrs") for mm in meta],
                        hy=[mm.get("hy") for mm in meta], study=[mm["group"] for mm in d["meta"]],
                        coef=coef.tolist(), names=names))
    print("interp done", [(names[i], round(coef[i], 3)) for i in top[:5]])


def stage_fusion():
    """LAGS + spatio-temporal gait features (concatenated), same protocols as main/binary/cohort."""
    res = {}
    def fuse(c):
        c = dict(c); c["fus"] = np.hstack([c["lags"], c["gt"]]); return c
    for ds, scheme in [("gaitpdb", "10-fold"), ("gaitndd", "5-fold"), ("gaitmat", "5-fold")]:
        d = load_cache(ds); y = np.array([m["label"] for m in d["meta"]]); keep = y >= 0
        c = fuse({k: v[keep] for k, v in d["cache"].items()})
        rr = [metrics(y[keep], cv_predict(lr, c["fus"], y[keep], splits(y[keep], scheme, r))) for r in range(A.reps)]
        res[ds] = dict(mean={k: float(np.nanmean([o[k] for o in rr])) for k in rr[0]},
                       std={k: float(np.nanstd([o[k] for o in rr])) for k in rr[0]})
    d = load_cache("gaitndd"); y = np.array([m["label"] for m in d["meta"]])
    for cl, nm in [(1, "ALS"), (2, "HD"), (3, "PD")]:
        idx = (y == 0) | (y == cl); c = fuse({k: v[idx] for k, v in d["cache"].items()}); yb = (y[idx] == cl).astype(int)
        rr = [metrics(yb, cv_predict(lr, c["fus"], yb, splits(yb, "5-fold", r))) for r in range(A.reps)]
        res["bin_" + nm] = dict(mean={k: float(np.mean([o[k] for o in rr])) for k in rr[0]})
    d = load_cache("gaitpdb"); y = np.array([m["label"] for m in d["meta"]]); study = np.array([m["group"] for m in d["meta"]])
    c = fuse(d["cache"]); out = {}
    for s in ["Ga", "Ju", "Si"]:
        te = np.where(study == s)[0]; tr = np.where(study != s)[0]
        P = cv_predict(lr, c["fus"], y, [(tr, te)]); out[s] = metrics(y[te], P[te])
    out["mean"] = {k: float(np.mean([out[s][k] for s in ["Ga", "Ju", "Si"]])) for k in out["Ga"]}
    res["cohort"] = out
    save("fusion", res); print(res, flush=True)


if __name__ == "__main__":
    st = {"main": stage_main, "binary": stage_binary, "cohort": stage_cohort, "reg": stage_reg,
          "ablation": stage_ablation, "robust": stage_robust, "clf": stage_clf,
          "runtime": stage_runtime, "interp": stage_interp, "fusion": stage_fusion}
    for s in (st if A.stage == "all" else A.stage.split(",")):
        t = time.time(); st[s](); print(f"[stage {s}] {time.time()-t:.0f}s", flush=True)
