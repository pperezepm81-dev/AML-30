"""Two calculations that need no patient data.

(A) How much between-center variation could one unmeasured patient factor generate by itself?
(B) Minimum sample size to develop a prediction model (Riley et al., BMJ 2020;368:m441).

Inputs: overall mortality, MOR and expected AUC. The defaults are the values reported in the article.

Usage: python 09_unmeasured_factor_and_sample_size.py [output folder] [mortality] [MOR] [AUC]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logit
from scipy.stats import norm

folder = sys.argv[1] if len(sys.argv) > 1 else "results"
MORTALITY, MOR, AUC = (float(sys.argv[i]) if len(sys.argv) > i else v for i, v in ((2, 0.067), (3, 2.58), (4, 0.65)))
os.makedirs(folder, exist_ok=True)
TAU = np.log(MOR) / (np.sqrt(2) * norm.ppf(0.75))


def center_sd(odds_ratio, low, high, spread):
    """SD of the center log-odds when the prevalence of the factor varies from low to high between centers."""
    prevalence = np.linspace(low, high, 4001) if spread == "even" else np.array([low, high])

    def center_risk(r):
        o = r / (1 - r) * odds_ratio
        return prevalence * o / (1 + o) + (1 - prevalence) * r
    r = brentq(lambda r: center_risk(r).mean() - MORTALITY, 1e-13, MORTALITY)
    return float(np.std(logit(center_risk(r))))


rows = [dict(spread=s, prevalence_low=lo, prevalence_high=hi, odds_ratio=o,
             percent_of_center_variance=100 * center_sd(o, lo, hi, s) ** 2 / TAU ** 2)
        for s in ("even", "half and half") for lo, hi in ((0.1, 0.3), (0.1, 0.5), (0, 1)) for o in (2, 3, 5, 10)]
A = pd.DataFrame(rows)
A.to_csv(f"{folder}/09a_unmeasured_factor.csv", index=False)
print(A.round(1).to_string(index=False))


def cox_snell_r2(c, prevalence):
    """Cox-Snell R2 when the score is normal, with SD 1, in deaths and in survivors, and has AUC c."""
    mu = np.sqrt(2) * norm.ppf(c)
    eta = lambda x: logit(prevalence) + mu * x - mu ** 2 / 2
    g1 = quad(lambda x: norm.pdf(x - mu) * (-np.logaddexp(0, -eta(x)) - np.log(prevalence)), -12, 12 + mu)[0]
    g0 = quad(lambda x: norm.pdf(x) * (-np.logaddexp(0, eta(x)) - np.log(1 - prevalence)), -12, 12 + mu)[0]
    return 1 - np.exp(-2 * (prevalence * g1 + (1 - prevalence) * g0))


r2 = cox_snell_r2(AUC, MORTALITY)
r2_max = 1 - (MORTALITY ** MORTALITY * (1 - MORTALITY) ** (1 - MORTALITY)) ** 2
rows = []
for p in (1, 5):
    n1 = p / ((0.9 - 1) * np.log(1 - r2 / 0.9))
    s = r2 / (r2 + 0.05 * r2_max)
    n2 = p / ((s - 1) * np.log(1 - r2 / s))
    n3 = (1.96 / 0.05) ** 2 * MORTALITY * (1 - MORTALITY)
    n = int(np.ceil(max(n1, n2, n3)))
    rows.append(dict(parameters=p, patients=n, deaths=int(np.ceil(n * MORTALITY))))
B = pd.DataFrame(rows)
B.to_csv(f"{folder}/09b_sample_size.csv", index=False)
print(B.to_string(index=False))
