"""Loaders for the three public PhysioNet gait datasets used in the paper.

* gaitpdb  : Gait in Parkinson's Disease (VGRF, 8+8 insole sensors, 100 Hz)
* gaitndd  : Gait Dynamics in Neuro-Degenerative Disease (left/right force, 300 Hz)
* gaitmat  : Gait Maturation Database (stride intervals of 50 children)
Each loader returns a list of dicts with keys X (T x c float array), fs, subject,
label, group and meta.  X channels are body-weight normalised (force datasets) or
stride intervals in seconds (gaitmat).
"""
import os
import glob
import numpy as np

SENSOR_Y = np.array([-800, -400, -400, 0, 0, 400, 400, 800], dtype=float) / 1000.0


def _trim(X, fs, sec=5.0):
    k = int(sec * fs)
    return X[k:-k] if X.shape[0] > 4 * k else X


def load_gaitpdb(root, records=("01",), with_meta=True):
    demo = {}
    with open(os.path.join(root, "demographics.txt")) as f:
        head = f.readline().split("\t")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 10 or not p[0].strip():
                continue
            def fl(v):
                try:
                    return float(v)
                except ValueError:
                    return np.nan
            demo[p[0].strip()] = dict(study=p[1], group=int(p[2]), sex=fl(p[4]), age=fl(p[5]),
                                      height=fl(p[6]), weight=fl(p[7]), hy=fl(p[8]),
                                      updrs=fl(p[9]), updrsm=fl(p[10]), tug=fl(p[11]))
    out = []
    for fn in sorted(glob.glob(os.path.join(root, "*_*.txt"))):
        b = os.path.basename(fn)
        if b[:2] not in ("Ga", "Ju", "Si"):
            continue
        sid, rec = b[:-4].split("_")
        if rec not in records:
            continue
        A = np.loadtxt(fn)
        L, R = A[:, 1:9], A[:, 9:17]
        FL, FR = A[:, 17], A[:, 18]
        W = np.mean(FL + FR) + 1e-9
        ML = (L @ SENSOR_Y) / W          # AP force moment (CoP proxy x force)
        MR = (R @ SENSOR_Y) / W
        X = np.c_[FL / W, FR / W, ML, MR]
        X = _trim(X, 100.0)
        m = demo.get(sid, {})
        lab = 1 if "Pt" in sid else 0
        out.append(dict(X=X, fs=100.0, subject=sid, label=lab, group=sid[:2],
                        meta=m, record=rec))
    return out


def load_gaitndd(root, fs_out=100.0):
    import wfdb
    desc = {}
    with open(os.path.join(root, "subject-description.txt")) as f:
        f.readline()
        for line in f:
            p = line.split("\t")
            if len(p) > 7 and p[0].strip():
                try:
                    sev = float(p[7])
                except ValueError:
                    sev = np.nan
                desc[p[0].strip()] = dict(group=p[1].strip(), age=float(p[2]) if p[2].strip() not in ("", "NaN") else np.nan,
                                          speed=p[6], severity=sev)
    classes = {"control": 0, "als": 1, "hunt": 2, "park": 3}
    out = []
    for hea in sorted(glob.glob(os.path.join(root, "*.hea"))):
        name = os.path.basename(hea)[:-4]
        cls = [k for k in classes if name.startswith(k)]
        if not cls:
            continue
        rec = wfdb.rdrecord(os.path.join(root, name))
        X = rec.p_signal.astype(float)
        X = np.nan_to_num(X, nan=0.0)
        q = int(round(rec.fs / fs_out))
        T = (X.shape[0] // q) * q
        X = X[:T].reshape(-1, q, X.shape[1]).mean(1)
        X = X - np.percentile(X, 5, axis=0)          # remove sensor offset (swing ~ 0)
        W = np.mean(X.sum(1)) + 1e-9
        X = _trim(X / W, fs_out, 20.0)               # first 20 s removed (start-up)
        out.append(dict(X=X, fs=fs_out, subject=name, label=classes[cls[0]], group=cls[0],
                        meta=desc.get(name, {}), record="1"))
    return out


def clean_intervals(x, k=3.0):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-9
    bad = np.abs(x - med) > k * mad
    y = x.copy()
    y[bad] = med
    return y


def load_gaitmat(root):
    import csv
    tab = {}
    with open(os.path.join(root, "table.csv")) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if row and row[0].strip():
                tab[int(row[0])] = dict(age_m=float(row[1]), sex=row[2], height=float(row[3]),
                                        leglen=float(row[5]), speed=float(row[6]), group=row[7].strip())
    out = []
    groups = {"Young": 0, "Middle": 1, "Old": 2}
    for fn in sorted(glob.glob(os.path.join(root, "*-*.txt"))):
        b = os.path.basename(fn)[:-4]
        sid = int(b.split("-")[0])
        A = np.loadtxt(fn)
        x = clean_intervals(A[:, 1])
        m = tab.get(sid, {})
        out.append(dict(X=x[:, None], fs=None, subject=str(sid), label=groups.get(m.get("group", ""), -1),
                        group=m.get("group", ""), meta=m, record="1", age=m.get("age_m", np.nan)))
    return out
