"""Subject-wise cross-validation and metrics."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, KFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.base import clone


def splits(y, scheme, rep=0):
    n = len(y)
    if scheme == "loo":
        return list(LeaveOneOut().split(np.zeros(n)))
    k = int(scheme.split("-")[0])
    return list(StratifiedKFold(k, shuffle=True, random_state=rep).split(np.zeros(n), y))


def cv_predict(make, X, y, folds):
    """Out-of-fold class probabilities (n x K)."""
    K = len(np.unique(y))
    P = np.zeros((len(y), K))
    for tr, te in folds:
        m = make()
        m.fit(X[tr], y[tr])
        if hasattr(m, "predict_proba"):
            P[te] = m.predict_proba(X[te])
        elif hasattr(m, "decision_function"):
            d = m.decision_function(X[te])
            if d.ndim == 1:
                p = 1 / (1 + np.exp(-d)); P[te] = np.c_[1 - p, p]
            else:
                e = np.exp(d - d.max(1, keepdims=True)); P[te] = e / e.sum(1, keepdims=True)
        else:
            pr = m.predict(X[te]); P[te, pr] = 1.0
    return P


def cv_regress(make, X, y, folds):
    yh = np.zeros(len(y))
    for tr, te in folds:
        m = make(); m.fit(X[tr], y[tr]); yh[te] = m.predict(X[te])
    return yh


def metrics(y, P):
    yh = P.argmax(1)
    K = P.shape[1]
    try:
        auc = roc_auc_score(y, P[:, 1]) if K == 2 else roc_auc_score(y, P, multi_class="ovr")
    except ValueError:
        auc = np.nan
    return dict(acc=accuracy_score(y, yh), bacc=balanced_accuracy_score(y, yh),
                f1=f1_score(y, yh, average="macro"), auc=auc)


def reg_metrics(y, yh):
    from scipy.stats import pearsonr, spearmanr
    return dict(mae=float(np.mean(np.abs(y - yh))), rmse=float(np.sqrt(np.mean((y - yh) ** 2))),
                r=float(pearsonr(y, yh)[0]), rho=float(spearmanr(y, yh)[0]))
