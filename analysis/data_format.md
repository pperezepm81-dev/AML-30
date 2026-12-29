# Data format

All analysis scripts read one CSV file with one row per patient. Our data are not provided: use your own data, or the invented data written by `make_synthetic_data.py`, to run the code.

| Column | Meaning | Unit | Needed by |
|---|---|---|---|
| `center` | Center code | text | all |
| `death_30d` | Death within 30 days of starting 7+3 | 0/1 | all |
| `age` | Age at diagnosis | years | all |
| `hemoglobin` | Hemoglobin | g/dL | all |
| `wbc` | White blood cells | per microliter | all |
| `neutrophils` | Absolute neutrophil count | per microliter | all |
| `platelets` | Platelets | 10^3 per microliter | all |
| `ldh` | Lactate dehydrogenase | U/L | 01, 02, 07, `fit_mixed_models.R` |
| `resource_limited` | Center characteristic to compare | 0/1 | 01, 02 |
| `creatinine`, `prothrombin_activity`, `mcv`, `mchc`, `mch`, `rdw` | Other laboratory tests | mg/dL, %, fL, g/dL, pg, % | 07 (`mcv`, `mchc`, `mch` and `rdw` also in 08) |
| `lymphocytes`, `monocytes`, `eosinophils`, `basophils` | Absolute counts | per microliter | 08 |
| `blasts`, `cci` | Peripheral blood blasts; Charlson Comorbidity Index | %; points | 08 |

Leave missing values empty.
