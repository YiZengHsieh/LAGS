"""Write LaTeX tables from results/*.json (all numbers come from the experiment run)."""
import os, sys, json
import numpy as np
from scipy.stats import binomtest

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(f"{R}/{n}.json"))
main, binary, cohort, reg, abl, rob, clf, rt, fus, mrank = (J(n) for n in
    ["main", "binary", "cohort", "reg", "ablation", "robust", "clf", "runtime", "fusion", "mean_rank"])
OURS = "LAGS (ours)"
f3 = lambda x: "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def bold_best(vals, higher=True):
    v = np.array([np.nan if x is None else x for x in vals], float)
    b = np.nanmax(v) if higher else np.nanmin(v)
    return [("\\textbf{" + f3(x) + "}") if x is not None and np.isfinite(x) and abs(x - b) < 1e-9 else f3(x) for x in v]


def mcnemar(ds, a, b):
    y = np.array(main[ds]["_y"])
    pa = np.array(main[ds][a]["P0"]).argmax(1) == y
    pb = np.array(main[ds][b]["P0"]).argmax(1) == y
    n01, n10 = int(np.sum(pa & ~pb)), int(np.sum(~pa & pb))
    if n01 + n10 == 0:
        return 1.0
    return binomtest(n01, n01 + n10, 0.5).pvalue


ms = [k for k in main["gaitpdb"] if not k.startswith("_")]
desc = {"GT": "spatio-temporal gait features", "MOM": "statistical moments", "PSD": "Welch band powers",
        "DWT": "Haar wavelet energies", "MSE": "multiscale sample entropy", "FRAC": "DFA / variability",
        "C22": "catch22", "ROCKET": "random conv. kernels", "COV": "delay-embedded covariance",
        "CYC": "mean gait-cycle waveform", "LAGS": "proposed"}
cols = {}
for ds in ["gaitpdb", "gaitndd", "gaitmat"]:
    cols[ds + "b"] = bold_best([main[ds].get(m, {}).get("mean", {}).get("bacc") for m in ms])
    cols[ds + "a"] = bold_best([main[ds].get(m, {}).get("mean", {}).get("auc") for m in ms])
rk = [x.replace(f3(v), f"{v:.2f}") for x, v in zip(bold_best([mrank[m] for m in ms], higher=False), [mrank[m] for m in ms])]
lines = []
for i, m in enumerate(ms):
    p = "--" if m == OURS else f"{mcnemar('gaitpdb', OURS, m):.2f}"
    lines.append(f"{i+1} & {m} & {cols['gaitpdbb'][i]} & {cols['gaitpdba'][i]} & {p} & {cols['gaitnddb'][i]} & "
                 f"{cols['gaitndda'][i]} & {cols['gaitmatb'][i]} & {rk[i]} \\\\")
with open(f"{OUT}/tab_main.tex", "w") as f:
    f.write("\\begin{table*}[!t]\\centering\\caption{Comparison with 20 algorithms (all re-implemented and run in this study). "
            "Balanced accuracy (BAcc) and AUC are means over 5 repeats of subject-wise stratified CV "
            "(gaitpdb $5\\times10$-fold; gaitndd and gait-maturation $5\\times5$-fold). $p$: exact McNemar test of LAGS vs.\\ the method on repeat 1 of gaitpdb. "
            "Rank: mean rank over the seven tasks of Fig.~\\ref{fig:rank}. Best value per column in bold. "
            "CYC methods need force cycles and are not applicable (--) to stride-interval data.}\\label{tab:main}\n"
            "\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{rlccccccc}\\toprule\n"
            "& & \\multicolumn{3}{c}{gaitpdb (PD vs.\\ CO)} & \\multicolumn{2}{c}{gaitndd (4-class)} & gait-mat. & \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}"
            "\\# & Method & BAcc & AUC & $p$ & BAcc & AUC & BAcc & Rank\\\\\\midrule\n" + "\n".join(lines) +
            f"\n\\midrule & LAGS+GT fusion (ours) & {f3(fus['gaitpdb']['mean']['bacc'])} & {f3(fus['gaitpdb']['mean']['auc'])} & -- & "
            f"{f3(fus['gaitndd']['mean']['bacc'])} & {f3(fus['gaitndd']['mean']['auc'])} & {f3(fus['gaitmat']['mean']['bacc'])} & -- \\\\\n"
            "\\bottomrule\\end{tabular}\\end{table*}\n")

# binary + cohort
cb = {c: bold_best([binary[c][m]["mean"]["auc"] for m in ms]) for c in ["ALS", "HD", "PD"]}
cc = {s: bold_best([cohort[m][s]["bacc"] for m in ms]) for s in ["Ga", "Ju", "Si", "mean"]}
cc["mean"] = bold_best([cohort[m]["mean"]["bacc"] for m in ms])
lines = [f"{m} & {cb['ALS'][i]} & {cb['HD'][i]} & {cb['PD'][i]} & {cc['Ga'][i]} & {cc['Ju'][i]} & {cc['Si'][i]} & {cc['mean'][i]}\\\\"
         for i, m in enumerate(ms)]
lines.append(f"\\midrule LAGS+GT fusion & {f3(fus['bin_ALS']['mean']['auc'])} & {f3(fus['bin_HD']['mean']['auc'])} & {f3(fus['bin_PD']['mean']['auc'])} & "
             f"{f3(fus['cohort']['Ga']['bacc'])} & {f3(fus['cohort']['Ju']['bacc'])} & {f3(fus['cohort']['Si']['bacc'])} & {f3(fus['cohort']['mean']['bacc'])}\\\\")
with open(f"{OUT}/tab_binary_cohort.tex", "w") as f:
    f.write("\\begin{table}[!t]\\centering\\caption{Left: gaitndd one-disease-vs-control AUC ($5\\times5$-fold). "
            "Right: gaitpdb leave-one-cohort-out balanced accuracy (train on two cohorts, test on the third; Si is treadmill walking).}\\label{tab:bincoh}\n"
            "\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\\begin{tabular}{lccc|cccc}\\toprule\n"
            "Method & ALS & HD & PD & Ga & Ju & Si & mean\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

# regression
rms = [k for k in reg["gaitpdb_hy"] if not k.startswith("_")]
c1 = bold_best([reg["gaitpdb_hy"][m]["mean"]["r"] for m in rms]); c2 = bold_best([reg["gaitpdb_hy"][m]["mean"]["mae"] for m in rms], False)
c3 = bold_best([reg["gaitpdb_updrs"][m]["mean"]["r"] for m in rms]); c4 = bold_best([reg["gaitpdb_updrs"][m]["mean"]["mae"] for m in rms], False)
am = [m for m in rms if m in reg["gaitmat_age"]]
c5 = bold_best([reg["gaitmat_age"].get(m, {}).get("mean", {}).get("mae") for m in rms], False)
c6 = bold_best([reg["gaitmat_age"].get(m, {}).get("mean", {}).get("r") for m in rms])
lines = [f"{m} & {c1[i]} & {c2[i]} & {c3[i]} & {c4[i]} & {c6[i]} & {c5[i]}\\\\" for i, m in enumerate(rms)]
with open(f"{OUT}/tab_reg.tex", "w") as f:
    f.write("\\begin{table}[!t]\\centering\\caption{Regression (mean of $5\\times5$-fold CV): Hoehn--Yahr stage and total UPDRS of the "
            f"PD patients of gaitpdb (n={len(reg['gaitpdb_hy']['_y'])} and {len(reg['gaitpdb_updrs']['_y'])}) and age in months of the gait-maturation children (n=50). "
            "$r$: Pearson correlation of out-of-fold predictions.}\\label{tab:reg}\n"
            "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular}{lcccccc}\\toprule\n"
            "& \\multicolumn{2}{c}{H\\&Y} & \\multicolumn{2}{c}{UPDRS} & \\multicolumn{2}{c}{Age}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
            "Method & $r$ & MAE & $r$ & MAE & $r$ & MAE\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

# ablation
ks = list(abl["gaitpdb"])
lines = []
for k in ks:
    a = abl["gaitpdb"][k]; b = abl["gaitndd"][k]; c = None if "scale" in k else abl["gaitmat"].get(k)
    lines.append(f"{k} & {a['dim']} & {f3(a['mean']['bacc'])} & {f3(a['mean']['auc'])} & {f3(b['mean']['bacc'])} & "
                 f"{f3(b['mean']['auc'])} & {'--' if c is None else f'{c['mean']['mae']:.2f}'} \\\\")
with open(f"{OUT}/tab_ablation.tex", "w") as f:
    f.write("\\begin{table}[!t]\\centering\\caption{Ablation of LAGS (mean of 5 CV repeats). Dim: feature dimension on gaitpdb. "
            "Gait-maturation column: age MAE in months (lower is better); -- = not applicable to stride-interval input.}\\label{tab:abl}\n"
            "\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\\begin{tabular}{lcccccc}\\toprule\n"
            "& & \\multicolumn{2}{c}{gaitpdb} & \\multicolumn{2}{c}{gaitndd} & mat.\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
            "Variant & Dim & BAcc & AUC & BAcc & AUC & MAE\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

# robustness
conds = sorted([k for k in rob if k.startswith("len")], key=lambda k: float(k[4:])) + \
        sorted([k for k in rob if k.startswith("snr")], key=lambda k: -float(k[4:]))
rm = list(rob[conds[0]])
head = " & ".join([f"{c[4:]} s" if c.startswith("len") else f"{c[4:]} dB" for c in conds])
lines = [f"{m} & " + " & ".join(bold_best([rob[c][mm]['bacc'] for mm in rm])[rm.index(m)] for c in conds) + "\\\\" for m in rm]
with open(f"{OUT}/tab_robust.tex", "w") as f:
    f.write("\\begin{table}[!t]\\centering\\caption{Robustness on gaitpdb (balanced accuracy, $3\\times10$-fold). Left: only the first $T$ seconds of each walk; "
            "right: white Gaussian noise added to every channel at the given SNR. Features recomputed for each condition.}\\label{tab:robust}\n"
            "\\scriptsize\\setlength{\\tabcolsep}{1.8pt}\\begin{tabular}{l" + "c" * len(conds) + "}\\toprule\n"
            f"Method & {head}\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

# classifier + runtime
ck = list(clf["gaitpdb"])
lines = [f"{k} & {f3(clf['gaitpdb'][k]['bacc'])} & {f3(clf['gaitpdb'][k]['auc'])} & {f3(clf['gaitndd'][k]['bacc'])} & {f3(clf['gaitndd'][k]['auc'])}\\\\" for k in ck]
with open(f"{OUT}/tab_clf.tex", "w") as f:
    f.write("\\begin{table}[!t]\\centering\\caption{Classifier trained on the same LAGS features (mean of 5 CV repeats).}\\label{tab:clf}\n"
            "\\scriptsize\\begin{tabular}{lcccc}\\toprule & \\multicolumn{2}{c}{gaitpdb} & \\multicolumn{2}{c}{gaitndd}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            "Classifier & BAcc & AUC & BAcc & AUC\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
r = {k: v for k, v in rt.items() if not k.startswith("_")}
lines = [f"{k} & {v:.1f}\\\\" for k, v in sorted(r.items(), key=lambda kv: kv[1])]
with open(f"{OUT}/tab_runtime.tex", "w") as f:
    f.write("\\begin{table}[!t]\\centering\\caption{Feature-extraction time per gaitpdb record (ms, one CPU core, mean over 20 records of "
            f"{rt['_mean_duration_s']:.0f} s on average).}}\\label{{tab:runtime}}\n"
            "\\scriptsize\\begin{tabular}{lc}\\toprule Features & ms / record\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
print("tables done")
