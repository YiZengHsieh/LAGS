"""Write numbers.tex: LaTeX macros for every number quoted in the paper text."""
import sys, json
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
R, OUT = sys.argv[1], sys.argv[2]
J = lambda n: json.load(open(f"{R}/{n}.json"))
main, binary, cohort, reg, abl, rob, clf, rt, interp, fus, mr = (J(n) for n in
    ["main", "binary", "cohort", "reg", "ablation", "robust", "clf", "runtime", "interp", "fusion", "mean_rank"])
O = "LAGS (ours)"
M = {}
def best(d, f, higher=True, excl=O):
    ks = [k for k in d if not k.startswith("_") and k != excl and f(d[k]) is not None and np.isfinite(f(d[k]))]
    k = max(ks, key=lambda k: f(d[k])) if higher else min(ks, key=lambda k: f(d[k]))
    return k, f(d[k])
for ds, t in [("gaitpdb", "pdb"), ("gaitndd", "ndd"), ("gaitmat", "mat")]:
    M[t + "Lb"] = main[ds][O]["mean"]["bacc"]; M[t + "La"] = main[ds][O]["mean"]["auc"]
    M[t + "Lbsd"] = main[ds][O]["std"]["bacc"]
    n, v = best(main[ds], lambda x: x["mean"]["bacc"]); M[t + "BestName"] = n; M[t + "Bestb"] = v
    M[t + "Besta"] = main[ds][n]["mean"]["auc"]
    ranks = sorted([k for k in main[ds] if not k.startswith("_")], key=lambda k: -main[ds][k]["mean"]["bacc"])
    M[t + "Pos"] = ranks.index(O) + 1; M[t + "N"] = len(ranks)
    M[t + "Fb"] = fus[ds]["mean"]["bacc"]; M[t + "Fa"] = fus[ds]["mean"]["auc"]
for c in ["ALS", "HD", "PD"]:
    M["bin" + c] = binary[c][O]["mean"]["auc"]; n, v = best(binary[c], lambda x: x["mean"]["auc"])
    M["bin" + c + "Best"] = n; M["bin" + c + "Bestv"] = v; M["binF" + c] = fus["bin_" + c]["mean"]["auc"]
M["cohL"] = cohort[O]["mean"]["bacc"]; n, v = best(cohort, lambda x: x["mean"]["bacc"]); M["cohBest"] = n; M["cohBestv"] = v
M["cohLSi"] = cohort[O]["Si"]["bacc"]; M["cohF"] = fus["cohort"]["mean"]["bacc"]
M["hyL"] = reg["gaitpdb_hy"][O]["mean"]["r"]; n, v = best(reg["gaitpdb_hy"], lambda x: x["mean"]["r"]); M["hyBest"] = n; M["hyBestv"] = v
M["hyLmae"] = reg["gaitpdb_hy"][O]["mean"]["mae"]
M["upL"] = reg["gaitpdb_updrs"][O]["mean"]["r"]; n, v = best(reg["gaitpdb_updrs"], lambda x: x["mean"]["r"], excl=None); M["upBest"] = n; M["upBestv"] = v
M["ageL"] = reg["gaitmat_age"][O]["mean"]["mae"]; M["ageLr"] = reg["gaitmat_age"][O]["mean"]["r"]
n, v = best(reg["gaitmat_age"], lambda x: x["mean"]["mae"], higher=False); M["ageBest"] = n; M["ageBestv"] = v
M["rankL"] = mr[O]; srt = sorted(mr, key=mr.get); M["rankPos"] = srt.index(O) + 1; M["rankBest"] = srt[0]; M["rankBestv"] = mr[srt[0]]
a = abl["gaitpdb"]
for k, t in [("LAGS (default)", "Def"), ("depth 1", "Done"), ("depth 3", "Dthree"), ("no time channel", "NoT"),
             ("no variability term", "NoV"), ("no delay channels", "NoD"), ("tau = 0.5 s", "TauF"), ("tau = 0.1 s", "TauO"),
             ("scales 1,2,4,8", "Sc"), ("fixed windows (2.5/5/10 s)", "Fix"), ("unit-time windows", "Unit")]:
    M["ab" + t] = a[k]["mean"]["bacc"]; M["abN" + t] = abl["gaitndd"][k]["mean"]["bacc"]
M["abMatDef"] = abl["gaitmat"]["LAGS (default)"]["mean"]["mae"]; M["abMatNoT"] = abl["gaitmat"]["no time channel"]["mean"]["mae"]
M["abMatUnit"] = abl["gaitmat"]["unit-time windows"]["mean"]["mae"]; M["abMatDthree"] = abl["gaitmat"]["depth 3"]["mean"]["mae"]
M["dimDef"] = a["LAGS (default)"]["dim"]; M["dimDthree"] = a["depth 3"]["dim"]
M["rtL"] = rt["LAGS (d=2)"]; M["rtLthree"] = rt["LAGS (d=3)"]; M["rtMSE"] = rt["MSE"]; M["rtROCKET"] = rt["ROCKET"]; M["rtDur"] = rt["_mean_duration_s"]
M["rob15L"] = rob["len:15"][O]["bacc"]; n = max(rob["len:15"], key=lambda k: rob["len:15"][k]["bacc"]); M["rob15Best"] = n; M["rob15Bestv"] = rob["len:15"][n]["bacc"]
M["rob5L"] = rob["snr:5"][O]["bacc"]; n = max(rob["snr:5"], key=lambda k: rob["snr:5"][k]["bacc"]); M["rob5Best"] = n; M["rob5Bestv"] = rob["snr:5"][n]["bacc"]
M["rob90L"] = rob["len:90"][O]["bacc"]; M["rob30L"] = rob["snr:30"][O]["bacc"]
M["clfRFndd"] = clf["gaitndd"]["RF"]["bacc"]; M["clfLRndd"] = clf["gaitndd"]["LR (default)"]["bacc"]; M["clfETpdb"] = clf["gaitpdb"]["ET"]["bacc"]
L = np.array([[np.nan if v is None else v for v in r] for r in interp["levy"]], float); y = np.array(interp["y"])
for i, t in enumerate(["LmA", "LsA", "LmL", "LmR"]):
    x0, x1 = L[y == 0, i], L[y == 1, i]; x0, x1 = x0[np.isfinite(x0)], x1[np.isfinite(x1)]
    M["p" + t] = mannwhitneyu(x0, x1).pvalue; M["med0" + t] = np.median(x0); M["med1" + t] = np.median(x1)
hy = np.array([np.nan if v is None else v for v in interp["hy"]], float); m = (y == 1) & np.isfinite(hy) & np.isfinite(L[:, 1])
r_, p_ = spearmanr(hy[m], L[m, 1]); M["rhoHy"] = r_; M["pRhoHy"] = p_; M["nRhoHy"] = int(m.sum())
M["topFeat"] = interp["top"][0][0]; M["Cfit"] = interp["C"]
def fmt(k, v):
    if isinstance(v, str):
        return v.replace("_", "\\_").replace("'", "$'$")
    if isinstance(v, (int, np.integer)):
        return str(v)
    if k.startswith("p") and k[1:2].isupper() or k == "pRhoHy":
        return f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"
    if k.startswith(("rt",)):
        return f"{v:.1f}"
    if k.startswith(("age", "abMat", "hyLmae")) or k == "rankL" or k == "rankBestv":
        return f"{v:.2f}"
    return f"{v:.3f}"
import re
with open(OUT, "w") as f:
    for k, v in M.items():
        name = "N" + re.sub(r"[^A-Za-z]", "", k.replace("1", "one").replace("0", "zero").replace("5", "five").replace("9", "nine").replace("3", "three"))
        f.write(f"\\newcommand{{\\{name}}}{{{fmt(k, v)}}}\n")
print(open(OUT).read())
