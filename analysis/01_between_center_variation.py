"""Median odds ratio (MOR) between centers and odds ratios for age and LDH, with profile likelihood intervals.

Mixed-effects logistic regression with a random intercept for center, fitted by maximum likelihood with the
Laplace approximation (the default of glmer in R). MOR = exp(sqrt(2 * tau2) * 0.6745), where tau2 is the
between-center variance.

Usage: python 01_between_center_variation.py data.csv [output folder]
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import chi2, norm

from common import arguments

CUT = chi2.ppf(0.95, 1)
AGE_CONTRAST = (45, 66)                       # 25th and 75th percentiles of age in our cohort
LDH_CONTRAST = (259, 815)                     # the same for LDH


def mor(tau):
    return float(np.exp(np.sqrt(2) * tau * norm.ppf(0.75)))


def likelihood(d, columns):
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in columns])
    y = d.death_30d.to_numpy(float)
    c = pd.factorize(d.center)[0]
    K = c.max() + 1

    def nll(b, tau):
        eta, u = X @ b, np.zeros(K)           # u: standardized center effects, at their conditional mode
        for _ in range(40):
            p = expit(eta + tau * u[c])
            step = np.clip((np.bincount(c, (y - p) * tau, K) - u) / (np.bincount(c, p * (1 - p) * tau ** 2, K) + 1), -1, 1)
            u += step
            if abs(step).max() < 1e-10:
                break
        e = eta + tau * u[c]
        p = expit(e)
        h = np.bincount(c, p * (1 - p) * tau ** 2, K) + 1
        return -(np.bincount(c, y * e - np.logaddexp(0, e), K) - u ** 2 / 2 - np.log(h) / 2).sum()
    return X.shape[1], K, nll


def analyse(label, d, columns):
    d = d.dropna(subset=columns) if columns else d
    k, K, nll = likelihood(d, columns)
    start = np.r_[-2.5, np.zeros(k - 1), -0.1]
    r = minimize(lambda v: nll(v[:-1], np.exp(v[-1])), start, method="BFGS")
    b, tau, best = r.x[:-1], np.exp(r.x[-1]), r.fun

    def tau_profile(t):
        return 2 * (minimize(nll, b, args=(t,), method="BFGS").fun - best) - CUT
    lo = brentq(tau_profile, 1e-4, tau, xtol=1e-4) if tau > 1e-3 and tau_profile(1e-4) > 0 else 0.0
    hi = brentq(tau_profile, max(tau, 1e-3), 8, xtol=1e-4)
    out = dict(model=label, patients=len(d), deaths=int(d.death_30d.sum()), centers=K, tau2=tau ** 2, MOR=mor(tau),
               MOR_low=mor(lo), MOR_high=mor(hi))

    for name, column, contrast in (("age", "age10", (AGE_CONTRAST[1] - AGE_CONTRAST[0]) / 10),
                                   ("LDH", "log_ldh", np.log(LDH_CONTRAST[1] / LDH_CONTRAST[0]))):
        if column not in columns:
            continue
        j = 1 + columns.index(column)
        rest = np.r_[np.delete(b, j), np.log(max(tau, 1e-3))]

        def coefficient_profile(a):
            f = lambda v: nll(np.insert(v[:-1], j, a), np.exp(v[-1]))
            return 2 * (minimize(f, rest, method="BFGS").fun - best) - CUT
        out[f"OR_{name}"] = np.exp(contrast * b[j])
        out[f"OR_{name}_low"] = np.exp(contrast * brentq(coefficient_profile, b[j] - 2, b[j], xtol=1e-4))
        out[f"OR_{name}_high"] = np.exp(contrast * brentq(coefficient_profile, b[j], b[j] + 2, xtol=1e-4))
    return out


if __name__ == "__main__":
    path, folder = arguments()
    d = pd.read_csv(path)
    d["age10"] = (d.age - 60) / 10
    d["log_wbc"], d["log_neutrophils"], d["log_platelets"] = np.log(d.wbc), np.log1p(d.neutrophils), np.log(d.platelets)
    d["log_ldh"] = np.log(d.ldh)
    blood_count = ["hemoglobin", "log_wbc", "log_neutrophils", "log_platelets"]
    for c in blood_count + ["log_ldh"]:       # centering helps the optimizer and does not change the odds ratios
        d[c] -= d[c].mean()

    rows = [analyse("Unadjusted", d, []), analyse("Age", d, ["age10"]),
            analyse("Age and blood count", d, ["age10"] + blood_count),
            analyse("Age and LDH", d, ["age10", "log_ldh"]),
            analyse("Age, blood count, and LDH", d, ["age10"] + blood_count + ["log_ldh"])]
    for value, group in d.groupby("resource_limited"):
        rows.append(analyse(f"Age, only centers with resource_limited = {value}", group, ["age10"]))
    for g in d.center.unique():               # exclude each center in turn
        rows.append(analyse(f"Age, without {g}", d[d.center != g], ["age10"]))
    table = pd.DataFrame(rows)
    table.to_csv(f"{folder}/01_median_odds_ratio.csv", index=False)
    print(table.round(2).to_string(index=False))
