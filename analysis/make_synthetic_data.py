"""Write an invented data set, to check that the analysis code runs.

Every number below was made up. Nothing was estimated from, or fitted to, the study patients,
so results obtained with this file mean nothing clinically.

Usage: python make_synthetic_data.py synthetic.csv
"""
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
CENTERS, PER_CENTER = 8, 100
n = CENTERS * PER_CENTER
center = np.repeat(np.arange(CENTERS), PER_CENTER)
center_effect = np.linspace(-1, 1, CENTERS)[center]
age = rng.uniform(20, 80, n).round()


def lognormal(center_value, spread, digits=0):
    return np.exp(rng.normal(np.log(center_value), spread, n)).round(digits)


risk = 1 / (1 + np.exp(-(-2 + 0.03 * (age - 50) + center_effect)))
d = pd.DataFrame(dict(
    center=[f"Synthetic {i + 1}" for i in center], death_30d=rng.binomial(1, risk), age=age,
    hemoglobin=rng.uniform(5, 14, n).round(1), wbc=lognormal(10000, 1), neutrophils=lognormal(2000, 1),
    platelets=lognormal(100, 0.5), ldh=lognormal(400, 0.5), creatinine=lognormal(1, 0.3, 2),
    prothrombin_activity=rng.uniform(50, 100, n).round(), mcv=rng.uniform(80, 110, n).round(1),
    mchc=rng.uniform(30, 36, n).round(1), mch=rng.uniform(26, 36, n).round(1), rdw=rng.uniform(12, 22, n).round(1),
    lymphocytes=lognormal(2000, 1), monocytes=lognormal(1000, 1), eosinophils=lognormal(50, 1),
    basophils=lognormal(50, 1), blasts=rng.uniform(0, 100, n).round(), cci=rng.integers(2, 7, n),
    resource_limited=(center >= CENTERS // 2).astype(int)))
for column in ("hemoglobin", "neutrophils", "platelets"):       # a few missing values
    d.loc[rng.choice(n, 8, replace=False), column] = np.nan
d.to_csv(sys.argv[1] if len(sys.argv) > 1 else "synthetic.csv", index=False)
