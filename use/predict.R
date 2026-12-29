# Calculate 30-day risk for a list of patients. Needs R and the jsonlite package.
#
#   Rscript predict.R example_patients.csv results.csv
#
# Research use only. Not for clinical use. See README.md for columns and units.
library(jsonlite)
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
models <- fromJSON(file.path(here, "..", "models", "aml30_models.json"), simplifyDataFrame = FALSE)$models

transform_value <- function(x, how) switch(how, identity = x, log = log(x), log_plus_1 = log(x + 1))
spline_term <- function(x, k) {
  pos3 <- function(u) pmax(u, 0)^3
  (pos3(x - k[1]) - pos3(x - k[2]) * (k[3] - k[1]) / (k[3] - k[2]) +
     pos3(x - k[3]) * (k[2] - k[1]) / (k[3] - k[2])) / (k[3] - k[1])^2
}
predict_risk <- function(model, patients) {
  lp <- rep(model$intercept, nrow(patients))
  for (v in model$predictors) {
    if (!v$name %in% names(patients)) return(rep(NA_real_, nrow(patients)))
    x <- transform_value(patients[[v$name]], v$transformation)
    x[!is.finite(x)] <- NA
    lp <- lp + v$coef_linear * x
    if (!is.null(v$knots)) lp <- lp + v$coef_nonlinear * spline_term(x, v$knots)
  }
  plogis(lp)
}

args <- commandArgs(TRUE)
if (length(args) != 2) stop("Usage: Rscript predict.R patients.csv results.csv")
patients <- read.csv(args[1])
risks <- sapply(models, predict_risk, patients = patients)
if (!is.matrix(risks)) risks <- t(risks)
colnames(risks) <- paste0("risk_", names(models))
write.csv(cbind(patients, round(risks, 4)), args[2], row.names = FALSE, na = "")
cat(nrow(patients), "patients,", length(models), "models:", args[2], "\n")
