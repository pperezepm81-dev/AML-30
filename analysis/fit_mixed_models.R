# Fit the mixed-effects models on all centers and write only what is needed to calculate a risk:
# coefficients rounded to 3 significant digits, rounded knots and the between-center variance.
# Nothing about individual patients or individual centers is written.
#
# Usage: Rscript fit_mixed_models.R data.csv output.json [imputations, default 20]
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "mixed_model_functions.R"))
library(jsonlite)
args <- commandArgs(TRUE)
m <- if (length(args) > 2) as.integer(args[3]) else 20L
d <- read_patients(args[1])
cbc <- c("hemoglobin", "wbc", "neutrophils", "platelets")

export <- function(variables, splines) {
  if (splines) {                              # validated models: splines, multiple imputation
    knots <- find_knots(d, variables, round_knots = TRUE)
    data <- impute(d, variables, if (anyNA(d[variables])) m else 1L, TRUE)
  } else {                                    # association models: linear terms, complete cases
    knots <- NULL
    data <- list(droplevels(d[complete.cases(d[variables]), ]))
  }
  fits <- parallel::mclapply(data, fit_mixed, variables = variables, knots = knots, mc.cores = cores())
  b <- signif(rowMeans(sapply(fits, fixef)), 3)
  list(intercept = b[[1]],
       predictors = lapply(variables, function(v) c(
         list(name = v, transformation = transform_of[[v]], coef_linear = b[[v]]),
         if (splines) list(knots = signif(knots[[v]], 5), coef_nonlinear = b[[paste0(v, "_nonlinear")]]))),
       between_center_variance = signif(mean(sapply(fits, function(f) as.numeric(VarCorr(f)$center))), 2))
}
models <- list(
  age_only = export("age", TRUE),
  age_blood_count = export(c("age", cbc), TRUE),
  age_linear = export("age", FALSE),
  age_blood_count_linear = export(c("age", cbc), FALSE),
  age_ldh = export(c("age", "ldh"), FALSE),
  age_blood_count_ldh = export(c("age", cbc, "ldh"), FALSE))
write_json(list(models = models), args[2], auto_unbox = TRUE, digits = NA, pretty = TRUE)
