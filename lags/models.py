"""Model zoo: LAGS (proposed) and the 20 comparison algorithms."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, RidgeClassifierCV, RidgeCV
from sklearn.svm import SVC, SVR
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestRegressor,
                              ExtraTreesRegressor, GradientBoostingRegressor)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import GridSearchCV

CS = np.logspace(-4, 1, 11)


def _pre():
    return [SimpleImputer(strategy="median"), StandardScaler()]


def lr():
    return make_pipeline(*_pre(), LogisticRegressionCV(Cs=CS, cv=5, max_iter=5000))


def svm():
    return make_pipeline(*_pre(), GridSearchCV(SVC(probability=True, random_state=0),
                                               {"C": [0.3, 1, 3, 10]}, cv=3))


def rf(n=300):
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n, random_state=0, n_jobs=1))


class TangentSpace:
    """Flatten SPD matrices via pyriemann tangent space (Riemannian mean reference)."""
    def __init__(self):
        from pyriemann.tangentspace import TangentSpace as TS
        self.ts = TS(metric="riemann")

    def fit(self, X, y=None):
        self.ts.fit(X); return self

    def transform(self, X):
        return self.ts.transform(X)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **k):
        return self


def build(name):
    """Return (feature_key, estimator) for a method name."""
    from pyriemann.classification import MDM
    zoo = {
        "GT-LR": ("gt", lr), "GT-SVM": ("gt", svm), "GT-RF": ("gt", rf),
        "GT-kNN": ("gt", lambda: make_pipeline(*_pre(), GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [3, 5, 9]}, cv=3))),
        "GT-GB": ("gt", lambda: make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(random_state=0))),
        "MOM-LDA": ("mom", lambda: make_pipeline(*_pre(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
        "MOM-NB": ("mom", lambda: make_pipeline(*_pre(), GaussianNB())),
        "MOM-ET": ("mom", lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(300, random_state=0))),
        "PSD-SVM": ("psd", svm), "PSD-RF": ("psd", rf),
        "DWT-SVM": ("dwt", svm), "DWT-RF": ("dwt", rf),
        "MSE-SVM": ("mse", svm), "FRAC-LR": ("frac", lr),
        "C22-RF": ("c22", rf),
        "ROCKET-Ridge": ("rocket", lambda: make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))),
        "COV-TS-LR": ("cov", lambda: make_pipeline(TangentSpace(), StandardScaler(), LogisticRegressionCV(Cs=CS, cv=5, max_iter=5000))),
        "COV-MDM": ("cov", lambda: MDM(metric="riemann")),
        "CYC-1NN": ("cyc", lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1))),
        "CYC-MLP": ("cyc", lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=2000, random_state=0))),
        "LAGS (ours)": ("lags", lr),
    }
    return zoo[name]


METHODS = ["GT-LR", "GT-SVM", "GT-RF", "GT-kNN", "GT-GB", "MOM-LDA", "MOM-NB", "MOM-ET",
           "PSD-SVM", "PSD-RF", "DWT-SVM", "DWT-RF", "MSE-SVM", "FRAC-LR", "C22-RF",
           "ROCKET-Ridge", "COV-TS-LR", "COV-MDM", "CYC-1NN", "CYC-MLP", "LAGS (ours)"]


def build_reg(name):
    """Regression counterparts used for severity / age regression."""
    from sklearn.model_selection import GridSearchCV as G
    ridge = lambda: make_pipeline(*_pre(), RidgeCV(alphas=np.logspace(-2, 5, 15)))
    zoo = {
        "GT-Ridge": ("gt", ridge),
        "GT-SVR": ("gt", lambda: make_pipeline(*_pre(), G(SVR(), {"C": [0.3, 1, 3, 10]}, cv=3))),
        "GT-RF": ("gt", lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(300, random_state=0))),
        "GT-GB": ("gt", lambda: make_pipeline(SimpleImputer(strategy="median"), GradientBoostingRegressor(random_state=0))),
        "GT-kNN": ("gt", lambda: make_pipeline(*_pre(), KNeighborsRegressor(5))),
        "MOM-ET": ("mom", lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(300, random_state=0))),
        "PSD-Ridge": ("psd", ridge), "DWT-Ridge": ("dwt", ridge),
        "FRAC-Ridge": ("frac", ridge), "C22-RF": ("c22", lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(300, random_state=0))),
        "ROCKET-Ridge": ("rocket", ridge),
        "COV-TS-Ridge": ("cov", lambda: make_pipeline(TangentSpace(), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 15)))),
        "CYC-MLP": ("cyc", lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-1, max_iter=3000, random_state=0))),
        "LAGS (ours)": ("lags", ridge),
    }
    return zoo[name]


REG_METHODS = ["GT-Ridge", "GT-SVR", "GT-RF", "GT-GB", "GT-kNN", "MOM-ET", "PSD-Ridge", "DWT-Ridge",
               "FRAC-Ridge", "C22-RF", "ROCKET-Ridge", "COV-TS-Ridge", "CYC-MLP", "LAGS (ours)"]
