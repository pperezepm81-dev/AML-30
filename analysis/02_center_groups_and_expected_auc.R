# (A) Comparison of two groups of centers (here, resource setting), adjusted for age, with an exact permutation
#     test that reassigns the group label between centers.
# (B) Association of age with death within centers and between centers.
# (C) Expected within-center AUC of a perfectly calibrated model (van Klaveren et al., Stat Med 2016).
#
# To compare other groups (for example public vs private centers of one country), select the rows and put the
# 0/1 group in the column resource_limited.
#
# Usage: Rscript 02_center_groups_and_expected_auc.R data.csv [output folder]
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(TRUE)
out <- if (length(args) > 1) args[2] else "results"
dir.create(out, showWarnings = FALSE, recursive = TRUE)

d <- read.csv(args[1])
d$center <- factor(d$center)
d$age10 <- d$age / 10
d$log_wbc <- log(d$wbc); d$log_neutrophils <- log(d$neutrophils + 1)
d$log_platelets <- log(d$platelets); d$log_ldh <- log(d$ldh)

fit <- function(formula, data) suppressMessages(suppressWarnings(
  glmer(formula, data = data, family = binomial, control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))))
tau2 <- function(m) as.numeric(VarCorr(m)$center)
mor  <- function(t2) exp(sqrt(2 * t2) * qnorm(0.75))
wald <- function(m, term) {
  b <- fixef(m)[[term]]; se <- sqrt(as.matrix(vcov(m))[term, term])
  exp(c(OR = b, low = b - 1.96 * se, high = b + 1.96 * se))
}

# A. Groups of centers -------------------------------------------------------------------------------
m0 <- fit(death_30d ~ age10 + (1 | center), d)
m1 <- fit(death_30d ~ age10 + resource_limited + (1 | center), d)
labels <- unique(d[, c("center", "resource_limited")])
combinations <- combn(nrow(labels), sum(labels$resource_limited))
permuted <- unlist(parallel::mclapply(seq_len(ncol(combinations)), function(k) {
  d$label <- as.integer(d$center %in% labels$center[combinations[, k]])
  tryCatch(fixef(fit(death_30d ~ age10 + label + (1 | center), d))[["label"]], error = function(e) NA_real_)
}, mc.cores = if (.Platform$OS.type == "windows") 1 else parallel::detectCores()))
observed <- fixef(m1)[["resource_limited"]]
groups <- data.frame(t(wald(m1, "resource_limited")), permutations = ncol(combinations),
                     permutation_p = mean(abs(permuted) >= abs(observed) - 1e-6, na.rm = TRUE),
                     MOR_age = mor(tau2(m0)), MOR_age_and_group = mor(tau2(m1)))
write.csv(groups, file.path(out, "02a_center_groups.csv"), row.names = FALSE); print(groups, digits = 3)

# B. Age within and between centers -------------------------------------------------------------------
d$age_center <- ave(d$age10, d$center)
d$age_within <- d$age10 - d$age_center
m2 <- fit(death_30d ~ age_within + age_center + (1 | center), d)
age <- rbind(within_centers = wald(m2, "age_within"), between_centers = wald(m2, "age_center"))
write.csv(age, file.path(out, "02b_age_within_between.csv")); print(age, digits = 3)

# C. Expected within-center AUC -------------------------------------------------------------------------
expected_auc <- function(p) {
  pairs <- outer(p, 1 - p); diag(pairs) <- 0
  wins <- outer(p, p, ">") + 0.5 * outer(p, p, "==")
  sum(pairs * wins) / sum(pairs)
}
by_center <- function(formula, variables, label) {
  data <- droplevels(d[complete.cases(d[, variables, drop = FALSE]), ])
  p <- fitted(fit(formula, data))             # patient risk, with the intercept of the patient's own center
  v <- tapply(p, data$center, expected_auc)
  data.frame(model = label, median = median(v), lowest = min(v), highest = max(v), centers = length(v))
}
cbc <- c("hemoglobin", "log_wbc", "log_neutrophils", "log_platelets")
expected <- rbind(
  by_center(death_30d ~ age10 + (1 | center), "age10", "Age"),
  by_center(reformulate(c("age10", cbc, "(1 | center)"), "death_30d"), c("age10", cbc), "Age and blood count"),
  by_center(death_30d ~ age10 + log_ldh + (1 | center), c("age10", "log_ldh"), "Age and LDH"))
write.csv(expected, file.path(out, "02c_expected_auc.csv"), row.names = FALSE); print(expected, digits = 3)
