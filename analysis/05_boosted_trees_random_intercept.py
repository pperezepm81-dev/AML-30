"""Between-center variation after flexible adjustment: boosted trees plus a random intercept for center (GPBoost).

Usage: python 05_boosted_trees_random_intercept.py data.csv [output folder] [bootstrap samples, default 300]
"""
import sys
import warnings

import gpboost as gpb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold

from common import arguments, load_ml_sample

warnings.filterwarnings("ignore")
PARAMETERS = dict(learning_rate=0.05, max_depth=2, num_leaves=4, min_data_in_leaf=20, lambda_l2=5, verbose=-1,
                  num_threads=1, seed=1)
TREES = [1, 5, 10, 20, 30, 50, 75, 100, 150, 200]


def fit(X, y, center, trees):
    gp = gpb.GPModel(group_data=center, likelihood="bernoulli_logit")
    gp.set_optim_params(params=dict(trace=False))
    return gpb.train(PARAMETERS, gpb.Dataset(X, y), num_boost_round=trees, gp_model=gp), gp


def mor(gp):
    v = gp.get_cov_pars()
    v = float(np.ravel(v.values if hasattr(v, "values") else v)[0])
    return float(np.exp(np.sqrt(2 * v) * norm.ppf(0.75)))


def cv_log_loss(X, y, center, trees):
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(10, shuffle=True, random_state=0).split(X, y):
        m, _ = fit(X[a], y[a], center[a], trees)
        p[b] = np.ravel(m.predict(X[b], group_data_pred=center[b], predict_var=False, pred_latent=False)["response_mean"])
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap(X, y, center, trees, seed):
    K = center.max() + 1
    index = [np.where(center == g)[0] for g in np.random.default_rng(seed).integers(0, K, K)]
    label = np.concatenate([np.full(len(i), j) for j, i in enumerate(index)])
    index = np.concatenate(index)
    try:
        return mor(fit(X[index], y[index], label, trees)[1])
    except Exception:
        return np.nan


if __name__ == "__main__":
    path, folder = arguments()
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    X, y, center, _ = load_ml_sample(path)
    y = y.astype(float)
    center = pd.factorize(center)[0]           # number the centers in order of appearance
    run = Parallel(n_jobs=-1)
    losses = run(delayed(cv_log_loss)(X, y, center, n) for n in TREES)
    trees = TREES[int(np.argmin(losses))]
    estimate = mor(fit(X, y, center, trees)[1])
    boots = run(delayed(bootstrap)(X, y, center, trees, s) for s in range(samples))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    t = pd.DataFrame([dict(trees=trees, MOR=estimate, low=lo, high=hi, bootstrap_samples=int(np.isfinite(boots).sum()))])
    t.to_csv(f"{folder}/05_boosted_trees_mor.csv", index=False)
    print(t.round(3).to_string(index=False))
