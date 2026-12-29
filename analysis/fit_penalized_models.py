"""Fit logistic regression (ridge) and elastic net without center identity on all complete cases.

Coefficients are converted to the original scale of each predictor and rounded to 3 significant digits.

Usage: python fit_penalized_models.py data.csv output.json
"""
import json
import sys

from common import MODELS, load_ml_sample

X, y, _, _ = load_ml_sample(sys.argv[1])
columns = [("age", "identity"), ("hemoglobin", "identity"), ("wbc", "log_plus_1"), ("neutrophils", "log_plus_1"),
           ("platelets", "log_plus_1")]
models = {}
for key, name in (("ridge_logistic", "Logistic regression"), ("elastic_net", "Elastic net")):
    scaler, model = (step for _, step in MODELS[name]().fit(X, y).steps)
    b = model.coef_[0] / scaler.scale_
    models[key] = dict(intercept=float(f"{model.intercept_[0] - (b * scaler.mean_).sum():.3g}"),
                       predictors=[dict(name=v, transformation=t, coef_linear=float(f"{c:.3g}")) for (v, t), c in zip(columns, b)])
json.dump(dict(models=models), open(sys.argv[2], "w"), indent=2)
