"""Calculate 30-day risk for a list of patients. Runs with Python 3 alone; nothing else has to be installed.

    python predict.py example_patients.csv results.csv

Each row of the input is one patient (see README.md for columns and units). Each model adds a column with the
predicted risk (0 to 1). It is left empty when a predictor is missing. Nothing is sent over the internet.

Research use only. Not for clinical use.
"""
import csv
import json
import math
import os
import sys

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "aml30_models.json")
TRANSFORM = {"identity": lambda x: x, "log": math.log, "log_plus_1": lambda x: math.log(x + 1)}


def spline_term(x, knots):
    a, b, c = knots
    cube = lambda u: max(u, 0) ** 3
    return (cube(x - a) - cube(x - b) * (c - a) / (c - b) + cube(x - c) * (b - a) / (c - b)) / (c - a) ** 2


def predict_risk(model, patient):
    """patient: dictionary with the predictors in original units. Returns None if a value is missing or invalid."""
    lp = model["intercept"]
    for v in model["predictors"]:
        try:
            x = TRANSFORM[v["transformation"]](float(patient[v["name"]]))
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(x):
            return None
        lp += v["coef_linear"] * x
        if "knots" in v:
            lp += v["coef_nonlinear"] * spline_term(x, v["knots"])
    return 1 / (1 + math.exp(-lp))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(MODEL_FILE, encoding="utf-8") as f:
        models = json.load(f)["models"]
    with open(sys.argv[1], newline="", encoding="utf-8-sig") as f:
        patients = list(csv.DictReader(f))
    if not patients:
        sys.exit("The input file has no patients.")
    for p in patients:
        for name, model in models.items():
            risk = predict_risk(model, p)
            p["risk_" + name] = "" if risk is None else f"{risk:.4f}"
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(patients[0]))
        w.writeheader()
        w.writerows(patients)
    print(f"{len(patients)} patients, {len(models)} models: {sys.argv[2]}")
