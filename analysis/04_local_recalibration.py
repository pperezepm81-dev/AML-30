"""Update the intercept of models trained in other centers with 10, 20 or 50 local patients.

At most half of each center is used for the update and the other half for testing (100 random divisions).
A normal prior (mean 0, SD 1) limits the size of the update.

Usage: python 04_local_recalibration.py data.csv [output folder]
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from common import MODELS, arguments, leave_center_out, load_ml_sample

REPEATS, SIZES = 100, (0, 10, 20, 50)


def update(lp, y):
    if len(y) == 0:
        return 0.0
    return minimize_scalar(lambda a: -(y * (lp + a) - np.logaddexp(0, lp + a)).sum() + a * a / 2,
                           bounds=(-5, 5), method="bounded").x


if __name__ == "__main__":
    path, folder = arguments()
    X, y, center, _ = load_ml_sample(path)
    centers = np.unique(center)
    predictions = {"Age only": leave_center_out("Logistic regression", X[:, :1], y, center)}
    predictions.update({m: leave_center_out(m, X, y, center) for m in MODELS if m != "SVM"})
    n_test = np.array([(center == g).sum() - (center == g).sum() // 2 for g in centers])

    loss = {}
    for name, p in predictions.items():
        lp = logit(np.clip(p, 1e-4, 1 - 1e-4))
        rng = np.random.default_rng(3)
        for k in SIZES:
            total = np.zeros((REPEATS, len(centers)))
            for r in range(REPEATS):
                for j, g in enumerate(centers):
                    i = rng.permutation(np.where(center == g)[0])
                    half = len(i) // 2
                    local, test = i[:min(k, half)], i[half:]
                    q = np.clip(expit(lp[test] + update(lp[local], y[local])), 1e-4, 1 - 1e-4)
                    total[r, j] = -(y[test] * np.log(q) + (1 - y[test]) * np.log(1 - q)).sum()
            loss[name, k] = total.mean(0)

    resampled = np.random.default_rng(11).integers(len(centers), size=(5000, len(centers)))      # resample centers
    rows = []
    for name in predictions:
        for k in SIZES[1:]:
            change = lambda i: (loss[name, k][i] - loss[name, 0][i]).sum() / n_test[i].sum()
            lo, hi = np.percentile([change(i) for i in resampled], [2.5, 97.5])
            rows.append(dict(model=name, local_patients=k, change_in_log_loss=change(np.arange(len(centers))), low=lo, high=hi))
    t = pd.DataFrame(rows)
    t.to_csv(f"{folder}/04_local_recalibration.csv", index=False)
    print(t.round(4).to_string(index=False))
