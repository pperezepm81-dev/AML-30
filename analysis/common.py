"""Functions shared by the Python analyses."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

BLOOD_COUNT = ["hemoglobin", "log1p_wbc", "log1p_neutrophils", "log1p_platelets"]
PREDICTORS = ["age"] + BLOOD_COUNT


def arguments():
    """Command line: script.py data.csv [output folder]"""
    if len(sys.argv) < 2:
        sys.exit(f"Usage: python {os.path.basename(sys.argv[0])} data.csv [output folder]")
    out = sys.argv[2] if len(sys.argv) > 2 else "results"
    os.makedirs(out, exist_ok=True)
    return sys.argv[1], out


def load_ml_sample(path):
    """Complete cases for age and blood count. Counts enter as log(x + 1)."""
    d = pd.read_csv(path)
    for v in ("wbc", "neutrophils", "platelets"):
        d["log1p_" + v] = np.log1p(d[v])
    d = d.dropna(subset=PREDICTORS).reset_index(drop=True)
    y = d.death_30d.to_numpy(int)
    center = pd.factorize(d.center, sort=True)[0]
    X = d[PREDICTORS].to_numpy(float)
    return X, y, center, np.eye(center.max() + 1)[center]      # the last item: center indicators


# Hyperparameters were set before any result was seen. scikit-learn >= 1.10: alpha = 1 / C.
MODELS = {
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=2000)),
    "Elastic net": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        l1_ratio=0.5, alpha=10.0, solver="saga", max_iter=3000)),
    "Random forest": lambda: RandomForestClassifier(200, min_samples_leaf=15, max_features="sqrt", random_state=1, n_jobs=1),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=1, gamma="scale", class_weight="balanced")),
    "XGBoost": lambda: XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, min_child_weight=5, subsample=0.8,
                                     colsample_bytree=0.8, reg_lambda=5, n_jobs=1, random_state=1),
}


def score(model, X):
    """Predicted risk; for SVM, the decision function, which is not a probability."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def auc(p, y):
    n1 = y.sum()
    n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_center_auc(p, y, center):
    """AUC in each center, averaged with weights equal to the number of death-survivor pairs."""
    parts = []
    for g in np.unique(center):
        i = center == g
        deaths = y[i].sum()
        if 0 < deaths < i.sum():
            parts.append((auc(p[i], y[i]), deaths * (i.sum() - deaths)))
    parts = np.array(parts)
    return (parts[:, 0] * parts[:, 1]).sum() / parts[:, 1].sum()


def smote(X, y, rng, ratio=0.5, k=5):
    """Add synthetic deaths until deaths / survivors = ratio."""
    P = X[y == 1]
    n_new = int(ratio * (y == 0).sum()) - len(P)
    if n_new <= 0 or len(P) < 3:
        return X, y
    s = StandardScaler().fit(X)
    neighbors = NearestNeighbors(n_neighbors=min(k, len(P) - 1) + 1).fit(s.transform(P)).kneighbors(s.transform(P))[1][:, 1:]
    i = rng.integers(len(P), size=n_new)
    j = neighbors[i, rng.integers(neighbors.shape[1], size=n_new)]
    u = rng.random((n_new, 1))
    return np.vstack([X, P[i] + u * (P[j] - P[i])]), np.r_[y, np.ones(n_new, int)]


def cross_validate(name, X, y, seed, oversampling="none"):
    """One repeat of stratified 10-fold cross-validation.

    oversampling: "none"; "training" (SMOTE inside the training folds);
    "before" (SMOTE before the split: leakage, shown on purpose);
    "before_shuffled" (the same, after shuffling the outcome: negative control).
    Returns the predictions, the outcome they refer to and the fold of each patient.
    """
    rng = np.random.default_rng(seed)
    if oversampling == "before_shuffled":
        y = rng.permutation(y)
    if oversampling.startswith("before"):
        X, y = smote(X, y, rng)
    p, fold = np.zeros(len(y)), np.zeros(len(y), int)
    for k, (train, test) in enumerate(StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y)):
        Xt, yt = smote(X[train], y[train], rng) if oversampling == "training" else (X[train], y[train])
        p[test] = score(MODELS[name]().fit(Xt, yt), X[test])
        fold[test] = k
    return p, y, fold


def leave_center_out(name, X, y, center):
    p = np.zeros(len(y))
    for g in np.unique(center):
        i = center == g
        p[i] = score(MODELS[name]().fit(X[~i], y[~i]), X[i])
    return p


def bootstrap_patients(y, B, seed=1):
    """Resample deaths and survivors separately."""
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    return [np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))] for _ in range(B)]
