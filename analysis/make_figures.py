"""Generate every result figure from results/*.json (no number is typed by hand)."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
J = lambda n: json.load(open(f"{R}/{n}.json"))
main, binary, cohort, reg, abl, rob, clf, rt, interp, fus = (J(n) for n in
    ["main", "binary", "cohort", "reg", "ablation", "robust", "clf", "runtime", "interp", "fusion"])
OURS = "LAGS (ours)"
C_OURS, C_B = "#c05621", "#7f9cc5"
DSN = {"gaitpdb": "PhysioNet gaitpdb", "gaitndd": "PhysioNet gaitndd", "gaitmat": "PhysioNet gait-maturation"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)


def bars(ds, metric="bacc", name=None, title=""):
    d = {k: v for k, v in main[ds].items() if not k.startswith("_")}
    ks = sorted(d, key=lambda k: d[k]["mean"][metric])
    fig, ax = plt.subplots(figsize=(3.5, 3.4))
    ax.barh(range(len(ks)), [d[k]["mean"][metric] for k in ks], xerr=[d[k]["std"][metric] for k in ks],
            color=[C_OURS if k == OURS else C_B for k in ks], ecolor="0.3", capsize=1.5)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=6.5)
    ax.set_xlabel(f"balanced accuracy ({metric}), mean ± sd over 5 repeats")
    ax.set_title(title, fontsize=8); ax.set_xlim(0, 1)
    save(fig, name)


bars("gaitpdb", name="bar_gaitpdb", title="gaitpdb: PD vs control (165 subj., 5x10-fold)")
bars("gaitndd", name="bar_gaitndd", title="gaitndd: CO/ALS/HD/PD 4-class (64 subj., 5x5-fold)")
bars("gaitmat", name="bar_gaitmat", title="gait-maturation: 3 age groups (43 children, 5x5-fold)")

# ROC on gaitpdb (repeat 0 out-of-fold probabilities)
y = np.array(main["gaitpdb"]["_y"])
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for k in [OURS, "MOM-ET", "CYC-MLP", "C22-RF", "COV-MDM", "GT-LR"]:
    P = np.array(main["gaitpdb"][k]["P0"])
    f, t, _ = roc_curve(y, P[:, 1])
    ax.plot(f, t, lw=1.8 if k == OURS else 1, color=C_OURS if k == OURS else None,
            label=f"{k} (AUC {main['gaitpdb'][k]['reps'][0]['auc']:.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=0.6); ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
ax.legend(fontsize=6); ax.set_title("ROC, gaitpdb PD vs control (repeat 1)", fontsize=8)
save(fig, "roc_gaitpdb")


def conf(ds, k, labels, name):
    yy = np.array(main[ds]["_y"]); P = np.array(main[ds][k]["P0"])
    C = confusion_matrix(yy, P.argmax(1), normalize="true")
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            ax.text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=7, color="w" if C[i, j] > 0.5 else "k")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{k}, {DSN[ds]}", fontsize=7)
    save(fig, name)


conf("gaitndd", OURS, ["CO", "ALS", "HD", "PD"], "cm_gaitndd_lags")
conf("gaitndd", "GT-RF", ["CO", "ALS", "HD", "PD"], "cm_gaitndd_gtrf")
conf("gaitmat", OURS, ["3-5y", "6-7y", "11-14y"], "cm_gaitmat_lags")

# binary AUC heatmap
ms = list(binary["ALS"].keys())
M = np.array([[binary[c][m]["mean"]["auc"] for c in ["ALS", "HD", "PD"]] for m in ms])
fig, ax = plt.subplots(figsize=(3.4, 4.2))
im = ax.imshow(M, cmap="viridis", vmin=0.4, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(3):
        ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=5.5, color="w" if M[i, j] < 0.75 else "k")
ax.set_xticks(range(3)); ax.set_xticklabels(["ALS vs CO", "HD vs CO", "PD vs CO"])
ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=6)
ax.set_title("gaitndd one-vs-control AUC (5x5-fold)", fontsize=8); fig.colorbar(im, ax=ax, fraction=0.04)
save(fig, "heat_binary")

# cross-cohort
top = sorted([k for k in cohort], key=lambda k: -cohort[k]["mean"]["bacc"])[:6]
if OURS not in top:
    top = top[:5] + [OURS]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
w = 0.8 / len(top)
for i, k in enumerate(top):
    ax.bar(np.arange(3) + i * w, [cohort[k][s]["bacc"] for s in ["Ga", "Ju", "Si"]], w,
           label=k, color=C_OURS if k == OURS else None)
ax.set_xticks(np.arange(3) + 0.4 - w / 2); ax.set_xticklabels(["test Ga", "test Ju", "test Si (treadmill)"])
ax.set_ylabel("balanced accuracy"); ax.set_ylim(0.3, 1); ax.legend(fontsize=5.5, ncol=2)
ax.set_title("gaitpdb leave-one-cohort-out", fontsize=8)
save(fig, "cohort")

# regression scatters
for key, nm, lab in [("gaitpdb_hy", "scatter_hy", "Hoehn-Yahr stage"), ("gaitpdb_updrs", "scatter_updrs", "UPDRS"),
                     ("gaitmat_age", "scatter_age", "age (months)")]:
    t = np.array(reg[key]["_y"]); yh = np.array(reg[key][OURS]["yh0"])
    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    ax.scatter(t, yh, s=10, alpha=0.7, color=C_OURS); lo, hi = min(t.min(), yh.min()), max(t.max(), yh.max())
    ax.plot([lo, hi], [lo, hi], "k:", lw=0.7)
    ax.set_xlabel(f"true {lab}"); ax.set_ylabel(f"predicted {lab}")
    mm = reg[key][OURS]["mean"]
    ax.set_title(f"LAGS-ridge, {key.split('_')[0]}: r={mm['r']:.2f}, MAE={mm['mae']:.2f}", fontsize=7)
    save(fig, nm)

# ablations
for ds, met in [("gaitpdb", "bacc"), ("gaitndd", "bacc"), ("gaitmat", "mae")]:
    d = abl[ds]; ks = [k for k in d if not (ds == "gaitmat" and "scale" in k)]
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    v = [d[k]["mean"][met] for k in ks]; e = [d[k]["std"][met] for k in ks]
    ax.barh(range(len(ks)), v, xerr=e, color=[C_OURS if "default" in k else C_B for k in ks], ecolor="0.3", capsize=1.5)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=6.5); ax.invert_yaxis()
    ax.axvline(d["LAGS (default)"]["mean"][met], color=C_OURS, ls=":", lw=0.8)
    ax.set_xlabel("balanced accuracy" if met == "bacc" else "age MAE (months, lower is better)")
    if met == "bacc":
        ax.set_xlim(min(v) - 0.08, max(v) + 0.05)
    ax.set_title(f"LAGS ablation, {DSN[ds]}", fontsize=8)
    save(fig, f"ablation_{ds}")

# robustness
for pref, nm, xl in [("len:", "robust_length", "recording length used (s)"), ("snr:", "robust_snr", "SNR of added noise (dB)")]:
    ks = [k for k in rob if k.startswith(pref)]
    xs = [float(k.split(":")[1]) for k in ks]
    o = np.argsort(xs)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in rob[ks[0]]:
        ax.plot(np.array(xs)[o], [rob[ks[i]][m]["bacc"] for i in o], marker="o", ms=3,
                lw=2 if m == OURS else 1, color=C_OURS if m == OURS else None, label=m)
    ax.set_xlabel(xl); ax.set_ylabel("balanced accuracy (gaitpdb, 3x10-fold)"); ax.legend(fontsize=5.5, ncol=2)
    ax.set_title("robustness, gaitpdb", fontsize=8)
    save(fig, nm)

# classifier choice
fig, ax = plt.subplots(figsize=(3.4, 2.3))
ks = list(clf["gaitpdb"]); w = 0.38
ax.bar(np.arange(len(ks)) - w / 2, [clf["gaitpdb"][k]["bacc"] for k in ks], w, label="gaitpdb", color=C_OURS)
ax.bar(np.arange(len(ks)) + w / 2, [clf["gaitndd"][k]["bacc"] for k in ks], w, label="gaitndd", color=C_B)
ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, fontsize=6.5, rotation=20); ax.set_ylabel("balanced accuracy")
ax.legend(fontsize=6); ax.set_title("classifier on LAGS features", fontsize=8); ax.set_ylim(0.3, 0.9)
save(fig, "clf_choice")

# runtime
r = {k: v for k, v in rt.items() if not k.startswith("_")}
ks = sorted(r, key=r.get)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.barh(range(len(ks)), [r[k] for k in ks], color=[C_OURS if "LAGS" in k else C_B for k in ks]); ax.set_xscale("log")
ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=6.5)
ax.set_xlabel(f"feature time per record (ms, single core, ~{rt['_mean_duration_s']:.0f} s walk)")
ax.set_title("feature-extraction cost (gaitpdb, 20 records)", fontsize=8)
save(fig, "runtime")

# interpretability: Lévy area distributions
L = np.array([[np.nan if v is None else v for v in row] for row in interp["levy"]], float)
yy = np.array(interp["y"])
labels = ["mean A(FL,FR)", "sd A(FL,FR)", "mean A(FL,FL')", "mean A(FR,FR')"]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0))
for i, ax in enumerate(axs):
    data = [L[yy == 0, i][np.isfinite(L[yy == 0, i])], L[yy == 1, i][np.isfinite(L[yy == 1, i])]]
    ax.boxplot(data, widths=0.6); ax.set_xticks([1, 2]); ax.set_xticklabels(["CO", "PD"]); ax.set_title(labels[i], fontsize=7)
    from scipy.stats import mannwhitneyu
    p = mannwhitneyu(*data).pvalue; ax.set_xlabel(f"Mann-Whitney p={p:.1e}", fontsize=6.5)
save(fig, "levy_box")

hy = np.array([np.nan if v is None else v for v in interp["hy"]], float)
fig, ax = plt.subplots(figsize=(2.8, 2.4))
m = (yy == 1) & np.isfinite(hy) & np.isfinite(L[:, 1])
ax.scatter(hy[m] + np.random.default_rng(0).uniform(-0.08, 0.08, m.sum()), L[m, 1], s=9, color=C_OURS, alpha=0.7)
from scipy.stats import spearmanr
rho, p = spearmanr(hy[m], L[m, 1])
ax.set_xlabel("Hoehn-Yahr stage (PD only)"); ax.set_ylabel("sd of one-cycle Lévy area A(FL,FR)")
ax.set_title(f"Spearman rho={rho:.2f} (p={p:.2g}), n={m.sum()}", fontsize=7)
save(fig, "levy_hy")

top = interp["top"][:12]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.barh(range(len(top)), [t[1] for t in top][::-1], color=[C_OURS if t[1] > 0 else C_B for t in top][::-1])
ax.set_yticks(range(len(top))); ax.set_yticklabels([t[0] for t in top][::-1], fontsize=6)
ax.set_xlabel("standardised LR coefficient (+ favours PD)"); ax.set_title("largest LAGS weights, gaitpdb", fontsize=8)
save(fig, "coef")

# repeat-wise boxplot for top methods on gaitpdb
d = {k: v for k, v in main["gaitpdb"].items() if not k.startswith("_")}
ks = sorted(d, key=lambda k: -d[k]["mean"]["bacc"])[:8]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.boxplot([[r["bacc"] for r in d[k]["reps"]] for k in ks], widths=0.6)
ax.set_xticks(range(1, len(ks) + 1)); ax.set_xticklabels(ks, rotation=35, fontsize=6, ha="right")
ax.set_ylabel("balanced accuracy per repeat"); ax.set_title("gaitpdb, variability over CV repeats", fontsize=8)
save(fig, "repeats_box")

# mean rank across tasks
tasks = {"gaitpdb": lambda m: main["gaitpdb"][m]["mean"]["bacc"], "gaitndd": lambda m: main["gaitndd"][m]["mean"]["bacc"],
         "gaitmat": lambda m: main["gaitmat"].get(m, {}).get("mean", {}).get("bacc", np.nan),
         "ALS": lambda m: binary["ALS"][m]["mean"]["auc"], "HD": lambda m: binary["HD"][m]["mean"]["auc"],
         "PD(ndd)": lambda m: binary["PD"][m]["mean"]["auc"], "cohort": lambda m: cohort[m]["mean"]["bacc"]}
ms = [k for k in main["gaitpdb"] if not k.startswith("_")]
ranks = []
for t, f in tasks.items():
    v = np.array([f(m) for m in ms], float); ok = np.isfinite(v)
    rk = np.full(len(ms), np.nan); order = (-v[ok]).argsort().argsort() + 1; rk[ok] = order; ranks.append(rk)
mr = np.nanmean(np.array(ranks), 0); o = np.argsort(mr)
fig, ax = plt.subplots(figsize=(3.4, 3.2))
ax.barh(range(len(ms)), mr[o][::-1], color=[C_OURS if ms[i] == OURS else C_B for i in o][::-1])
ax.set_yticks(range(len(ms))); ax.set_yticklabels([ms[i] for i in o][::-1], fontsize=6.5)
ax.set_xlabel("mean rank over 7 tasks (lower is better)"); ax.set_title("overall ranking", fontsize=8)
save(fig, "mean_rank")
json.dump({ms[i]: float(mr[i]) for i in range(len(ms))}, open(f"{R}/mean_rank.json", "w"), indent=1)
print("figures done")
