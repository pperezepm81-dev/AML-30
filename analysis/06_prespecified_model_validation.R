# Internal-external cross-validation: train in all centers but one, test in the center left out.
# Models: age alone, and the prespecified model (age and blood count). Splines with 3 knots, random intercept for center,
# multiple imputation inside the training data. Center results are pooled by random-effects meta-analysis.
#
# Usage: Rscript 06_prespecified_model_validation.R data.csv [output folder] [imputations, default 20]
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "mixed_model_functions.R"))
suppressPackageStartupMessages({ library(pROC); library(metafor) })
args <- commandArgs(TRUE)
out <- if (length(args) > 1) args[2] else "results"
m <- if (length(args) > 2) as.integer(args[3]) else 20L
dir.create(out, showWarnings = FALSE, recursive = TRUE)
# Random-effects meta-analysis (REML, Knapp-Hartung). If the search does not converge, it is repeated with smaller steps.
pool_random <- function(y, se) tryCatch(rma(yi = y, sei = se, method = "REML", test = "knha"), error = function(e)
  rma(yi = y, sei = se, method = "REML", test = "knha", control = list(stepadj = 0.25, maxiter = 10000)))
d <- read_patients(args[1])
logit <- qlogis

performance <- function(y, lp) {
  v <- c(auc = NA, se_auc = NA, slope = NA, se_slope = NA, log_oe = NA, se_log_oe = NA)
  if (length(unique(y)) == 2) {
    r <- roc(y, lp, quiet = TRUE, direction = "<"); a <- as.numeric(auc(r))
    v[1:2] <- c(logit(a), sqrt(as.numeric(var(r))) / (a * (1 - a)))
    s <- suppressWarnings(glm(y ~ lp, family = binomial))
    if (s$converged) v[3:4] <- summary(s)$coefficients[2, 1:2]
  }
  if (sum(y) > 0) v[5:6] <- c(log(sum(y) / sum(plogis(lp))), sqrt(1 / sum(y)))
  v
}
rubin <- function(estimate, se) {
  ok <- is.finite(estimate); e <- estimate[ok]; s <- se[ok & is.finite(se)]
  if (!length(e) || !length(s)) return(c(NA, NA))
  c(mean(e), sqrt(mean(s^2) + (1 + 1 / length(e)) * if (length(e) > 1) var(e) else 0))
}
validate_in <- function(g, variables) {
  train <- droplevels(d[d$center != g, ]); test <- d[d$center == g, ]
  knots <- find_knots(train, variables)
  M <- if (anyNA(d[variables])) m else 1L
  train_m <- impute(train, variables, M, TRUE); test_m <- impute(test, variables, M, FALSE)
  P <- sapply(seq_len(M), function(i)
    performance(test$death_30d, linear_predictor(fixef(fit_mixed(train_m[[i]], variables, knots)), test_m[[i]], variables, knots)))
  data.frame(center = g, patients = nrow(test), deaths = sum(test$death_30d),
             t(c(setNames(rubin(P["auc", ], P["se_auc", ]), c("auc", "se_auc")),
                 setNames(rubin(P["slope", ], P["se_slope", ]), c("slope", "se_slope")),
                 setNames(rubin(P["log_oe", ], P["se_log_oe", ]), c("log_oe", "se_log_oe")))))
}
pool <- function(x, value, se, back, name) {
  x <- x[is.finite(x[[value]]) & is.finite(x[[se]]) & x[[se]] > 0, ]
  r <- predict(pool_random(x[[value]], x[[se]]))
  data.frame(measure = name, centers = nrow(x), estimate = back(r$pred), low = back(r$ci.lb), high = back(r$ci.ub),
             prediction_low = back(r$pi.lb), prediction_high = back(r$pi.ub))
}
models <- list(age_only = "age", age_blood_count = c("age", "hemoglobin", "wbc", "neutrophils", "platelets"))
result <- do.call(rbind, lapply(names(models), function(name) {
  x <- do.call(rbind, parallel::mclapply(levels(d$center), validate_in, variables = models[[name]],
                                         mc.cores = cores(), mc.preschedule = FALSE))
  write.csv(x, file.path(out, paste0("06_centers_", name, ".csv")), row.names = FALSE)
  cbind(model = name, rbind(pool(x, "auc", "se_auc", plogis, "AUC within center"),
                            pool(x[is.finite(x$se_slope), ], "slope", "se_slope", identity, "Calibration slope"),
                            pool(x[is.finite(x$se_slope), ], "log_oe", "se_log_oe", exp, "Observed/expected deaths")))
}))
write.csv(result, file.path(out, "06_pooled_performance.csv"), row.names = FALSE)
print(result, digits = 3)
