# Early death after 7+3 in acute myeloid leukemia: models and code

**Research only. Not for clinical use.** In centers outside the training data, these models did not separate well the patients who died from those who survived, and did not reliably predict the number of deaths. Do not use them to decide who should receive 7+3.

This repository has the models that can be shared without exposing patients or centers, a calculator, and the code of the analyses. The study included 1,053 adults with newly diagnosed AML treated with 7+3 at 12 centers in 5 countries; 71 died within 30 days.

**It contains no patient data, no result of any individual center, and no center name.** The data are not provided here.

## Use the models

| I want to | Open | Needs |
|---|---|---|
| Try one patient | `use/calculator.html` (download it and double-click) | A web browser, no internet |
| Calculate the risk of a list of patients | `python use/predict.py patients.csv results.csv` | Python 3, no packages |
| The same in R | `Rscript use/predict.R patients.csv results.csv` | R and `jsonlite` |
| Read the coefficients | `models/aml30_models.json` | – |

`use/example_patients.csv` has five fictitious patients and shows the format. All values are from diagnosis:

| Column | Unit |
|---|---|
| `age` | years |
| `hemoglobin` | g/dL |
| `wbc` | cells per microliter (12000, not 12) |
| `neutrophils` | cells per microliter, absolute count |
| `platelets` | 10^3 per microliter (50, not 50000) |
| `ldh` | U/L |

Enter the original values; the code applies the logarithms. If a predictor is missing, the models that need it return no result.

## Models included

| Name | Predictors | Type | Fitted in (patients/deaths) |
|---|---|---|---|
| `age_only` | Age | Mixed logistic, spline | 1,053/71 |
| `age_blood_count` (prespecified) | Age, hemoglobin, white cells, neutrophils, platelets | Mixed logistic, splines, 20 imputations | 1,053/71 |
| `age_linear` | Age | Mixed logistic, linear | 1,053/71 |
| `age_blood_count_linear` | Age and blood count | Mixed logistic, linear | 1,022/66 |
| `age_ldh` | Age and LDH | Mixed logistic, linear | 907/67 |
| `age_blood_count_ldh` | Age, blood count, and LDH | Mixed logistic, linear | 885/62 |
| `ridge_logistic` | Age and blood count | Logistic regression, ridge penalty | 1,022/66 |
| `elastic_net` | Age and blood count | Logistic regression, elastic net penalty | 1,022/66 |

- **Mixed logistic models** have a random intercept for center. Here it is set to zero, so the risk refers to an average center. The file gives the between-center variance, from which the median odds ratio (MOR) is calculated: exp(√(2 × variance) × 0.6745). Rounding may change its second decimal.
- **The four linear models** describe associations (MOR and odds ratios in the article). They were not validated for prediction.
- **Every model is a final fit in all eligible patients.** The performance below comes from cross-validation of the same modeling strategy, not from these exact coefficients, which have not been tested in other data.

| Model | AUC within held-out centers (95% CI) | Calibration slope (95% CI) | Observed/expected deaths (95% CI; 95% prediction interval) |
|---|---|---|---|
| `age_only` | 0.65 (0.57–0.71) | 0.87 (0.23–1.52) | 1.48 (0.67–3.25; 0.15–14.20) |
| `age_blood_count` | 0.57 (0.45–0.67) | 0.40 (−0.02–0.83) | 1.39 (0.70–2.76; 0.18–10.70) |
| `ridge_logistic` | 0.62 (0.52–0.73) | – | – |
| `elastic_net` | 0.62 (0.52–0.72) | – | – |

The first two were pooled by random-effects meta-analysis; the last two were averaged across centers, weighted by the number of pairs of patients who died and survived.

## Models not included, and why

We left out every fitted model that could expose patients or centers, directly or by reverse engineering. The code to train them on other data is in `analysis/`.

| Model | Reason |
|---|---|
| Support vector machine | The fitted model stores the data of individual patients (support vectors). |
| Random forest, XGBoost, LightGBM | The trees split at values taken from patients, and their leaves describe small groups. Combined, they can reveal individual values or whether a person took part. |
| Boosted trees with a random intercept for center | The same reason, plus an estimate for each center. |
| Any model with center identity | The coefficient of each center reveals its mortality and could identify the hospital. |
| Models of subgroups of centers, or without one center | Comparing them with the full model could reveal the mortality of one center or of a small group. |
| Models with a group of centers as a predictor (resource setting; public or private) | They describe the mortality of a small number of hospitals. |
| Models trained with SMOTE | Synthetic patients are built from real ones. These models were fitted only to show the effect of data leakage. |
| Single-center XGBoost model from the earlier study | A tree model from one center with few deaths. |
| Models fitted in each round of cross-validation | Comparing rounds could isolate the patients or the center left out. |

The models that are included have only a few coefficients, each estimated from all eligible patients together. As an extra precaution, coefficients are rounded to 3 significant digits, spline knots and predictor ranges are rounded to 2, and standard errors are omitted. Rounding changes the predicted risk by less than 1 percentage point.

## Analysis code

The scripts in `analysis/` run on your own data, in the format described in `analysis/data_format.md`. To see them work without real data, create an invented data set:

```
pip install -r requirements.txt
cd analysis
python make_synthetic_data.py synthetic.csv
python 01_between_center_variation.py synthetic.csv results
```

The invented data were not derived from the study, so their results have no clinical meaning.

| Script | Analysis |
|---|---|
| `01_between_center_variation.py` | MOR and odds ratios for age and LDH, with profile likelihood intervals |
| `02_center_groups_and_expected_auc.R` | Groups of centers with permutation test; age within and between centers; expected AUC |
| `03_machine_learning_and_center.py` | Five algorithms with and without center identity, held-out centers, SMOTE, permutation importance, 10% cutoff |
| `04_local_recalibration.py` | Updating the intercept with local patients |
| `05_boosted_trees_random_intercept.py` | MOR after adjustment with boosted trees |
| `06_prespecified_model_validation.R` | Validation of `age_only` and `age_blood_count` in held-out centers |
| `07_algorithms_vs_age.R` | Tuned algorithms compared with age alone |
| `08_step_by_step.R` | From a single-center analysis with leakage to validation in other centers. Name one center, and optionally the set of centers of the last step |
| `09_unmeasured_factor_and_sample_size.py` | Effect of an unmeasured factor; sample size |
| `fit_mixed_models.R`, `fit_penalized_models.py` | Final fits, exported as in `models/aml30_models.json` |

R packages: `lme4`, `mice`, `jsonlite`, `pROC`, `metafor`, `glmnet`, `ranger`, `e1071`, `lightgbm`, `xgboost`. The results of these scripts can include values for each center of your data. Review them before sharing.
