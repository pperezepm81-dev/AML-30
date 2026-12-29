"""Five algorithms with and without center identity, in held-out centers, and with SMOTE at the right and wrong step.

Outputs: AUC overall and within centers; AUC gain from center identity; permutation importance;
classification at a 10% predicted risk.

Center identity can only be used for centers that took part in training.

Usage: python 03_machine_learning_and_center.py data.csv [output folder]
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from common import (MODELS, arguments, auc, bootstrap_patients, cross_validate, leave_center_out, load_ml_sample, score,
                    within_center_auc)

REPEATS, SHUFFLES, B, CUTOFF = 10, 5, 1000, 0.10


def permutation_scores(name, X, y, r, groups):
    """Predictions of one repeat, before and after shuffling each group of predictors in the test folds."""
    rng = np.random.default_rng(1000 + r)
    base, shuffled = np.zeros(len(y)), {g: np.zeros((SHUFFLES, len(y))) for g in groups}
    for train, test in StratifiedKFold(10, shuffle=True, random_state=r).split(X, y):
        m = MODELS[name]().fit(X[train], y[train])
        base[test] = score(m, X[test])
        for g, columns in groups.items():
            for k in range(SHUFFLES):
                Z = X[test].copy()
                Z[:, columns] = Z[rng.permutation(len(test))][:, columns]
                shuffled[g][k, test] = score(m, Z)
    return base, shuffled


if __name__ == "__main__":
    path, folder = arguments()
    X, y, center, indicators = load_ml_sample(path)
    XC = np.hstack([X, indicators])
    boots = bootstrap_patients(y, B)
    run = Parallel(n_jobs=-1)

    def repeats(name, data, oversampling="none"):
        return run(delayed(cross_validate)(name, data, y, r, oversampling) for r in range(REPEATS))

    def interval(f):
        return np.nanpercentile([f(i) for i in boots], [2.5, 97.5])

    # Death-survivor pairs from the same center. A held-out death lowers the mortality of its own center in the
    # training data, so predictions from different folds are not comparable: only pairs from the same fold count.
    I, J = np.where((y[:, None] == 1) & (y[None] == 0) & (center[:, None] == center[None]))

    def same_fold_auc(result):
        wins = np.zeros(len(I))
        used = np.zeros(len(I))
        for p, _, fold in result:
            same = fold[I] == fold[J]
            wins += same * ((p[I] > p[J]) + 0.5 * (p[I] == p[J]))
            used += same

        def value(i):
            w = np.bincount(i, minlength=len(y))
            w = w[I] * w[J]
            return (w * wins).sum() / (w * used).sum()
        return value

    everyone = np.arange(len(y))
    auc_rows, gain_rows, class_rows, importance_rows = [], [], [], []

    def add_auc(name, setting, metric, f):
        auc_rows.append(dict(model=name, setting=setting, metric=metric, auc=f(everyone), **dict(zip(("low", "high"), interval(f)))))

    def add_classification(name, setting, p):
        def values(i):
            h, t = p[i] >= CUTOFF, y[i] == 1
            tp, fp, fn, tn = (h & t).sum(), (h & ~t).sum(), (~h & t).sum(), (~h & ~t).sum()
            return tp, fp, fn, tn, tp / (tp + fn), tn / (tn + fp), tp / max(tp + fp, 1), tn / max(tn + fn, 1)
        names = ("TP", "FP", "FN", "TN", "sensitivity", "specificity", "PPV", "NPV")
        class_rows.append(dict(model=name, setting=setting, **dict(zip(names, values(everyone)))))

    p_center = np.mean([r[0] for r in repeats("Logistic regression", indicators)], axis=0)
    add_auc("Center identity alone", "with center identity", "overall", lambda i: auc(p_center[i], y[i]))

    rng = np.random.default_rng(1)
    members = [np.where(center == g)[0] for g in range(center.max() + 1)]
    center_boots = [np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))]) for _ in range(B)]

    for name in MODELS:
        without, with_ = repeats(name, X), repeats(name, XC)
        p0, p1 = (np.mean([r[0] for r in v], axis=0) for v in (without, with_))
        p_smote = np.mean([r[0] for r in repeats(name, X, "training")], axis=0)
        p_out = leave_center_out(name, X, y, center)

        for setting, p, v in (("without center identity", p0, without), ("with center identity", p1, with_)):
            add_auc(name, setting, "overall", lambda i: auc(p[i], y[i]))
            add_auc(name, setting, "within center, same fold", same_fold_auc(v))
        add_auc(name, "center held out", "overall", lambda i: auc(p_out[i], y[i]))
        add_auc(name, "center held out", "within center", lambda i: within_center_auc(p_out[i], y[i], center[i]))
        add_auc(name, "SMOTE in the training folds", "overall", lambda i: auc(p_smote[i], y[i]))
        for setting, how in (("SMOTE before the split (leakage)", "before"),
                             ("SMOTE before the split, outcome shuffled", "before_shuffled")):
            v = np.mean([auc(p, t) for p, t, _ in repeats(name, X, how)])
            auc_rows.append(dict(model=name, setting=setting, metric="overall", auc=v))

        gain = lambda i: auc(p1[i], y[i]) - auc(p0[i], y[i])
        lo, hi = np.nanpercentile([gain(i) for i in center_boots], [2.5, 97.5])
        gain_rows.append(dict(model=name, gain=gain(everyone), low=lo, high=hi, bootstrap="centers"))

        if name != "SVM":                     # this SVM does not return probabilities
            for setting, p in (("without center identity", p0), ("with center identity", p1), ("center held out", p_out)):
                add_classification(name, setting, p)

        groups = {"center identity": list(range(X.shape[1], XC.shape[1])), "age": [0], "blood count": [1, 2, 3, 4]}
        res = run(delayed(permutation_scores)(name, XC, y, r, groups) for r in range(REPEATS))
        for g in groups:
            drop = lambda i: np.mean([auc(b[i], y[i]) - np.mean([auc(s[i], y[i]) for s in sh[g]]) for b, sh in res])
            lo, hi = np.percentile([drop(i) for i in boots[:200]], [2.5, 97.5])
            importance_rows.append(dict(model=name, shuffled=g, auc_drop=drop(everyone), low=lo, high=hi))
        print(name, "done", flush=True)

    for file, rows in (("03a_auc", auc_rows), ("03b_gain_from_center_identity", gain_rows),
                       ("03c_permutation_importance", importance_rows), ("03d_classification_10_percent", class_rows)):
        t = pd.DataFrame(rows)
        t.to_csv(f"{folder}/{file}.csv", index=False)
        print("\n" + file + "\n" + t.round(3).to_string(index=False))
