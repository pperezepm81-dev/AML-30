# How the AUC changes from a single-center analysis with leakage to validation in other centers (XGBoost).
#   A. SMOTE and undersampling before the split (leakage), in one center; and the same with the outcome shuffled
#   B. The same, resampling only the training set
#   C. The model of step B, trained in the whole center, applied to the other centers
#   D. A model retrained with each center held out in turn (blood count, age and CCI; no SMOTE)
#   E. A chosen set of centers, eight predictors, SMOTE only in the training centers:
#      alone; adding the observed mortality of the held-out center (leakage); adding mortality known from training only
#
# Choosing centers by their number of deaths, as step E did in our study, makes the sample depend on the outcome.
#
# Usage: Rscript 08_step_by_step.R data.csv center_name [output folder] [splits, default 100] [centers of step E, separated by ;]
suppressPackageStartupMessages({ library(xgboost); library(pROC); library(metafor) })
args <- commandArgs(TRUE)
out <- if (length(args) > 2) args[3] else "results"
splits <- if (length(args) > 3) as.integer(args[4]) else 100L
chosen <- if (length(args) > 4) strsplit(args[5], ";")[[1]] else character(0)
dir.create(out, showWarnings = FALSE, recursive = TRUE)
# Random-effects meta-analysis (REML, Knapp-Hartung). If the search does not converge, it is repeated with smaller steps.
pool_random <- function(y, se) tryCatch(rma(yi = y, sei = se, method = "REML", test = "knha"), error = function(e)
  rma(yi = y, sei = se, method = "REML", test = "knha", control = list(stepadj = 0.25, maxiter = 10000)))
d <- read.csv(args[1]); d$center <- as.character(d$center)
CBC <- c("hemoglobin", "wbc", "neutrophils", "lymphocytes", "monocytes", "eosinophils", "basophils", "platelets", "blasts",
         "mcv", "mchc", "mch", "rdw")
EIGHT <- c("hemoglobin", "age", "cci", "mcv", "mchc", "lymphocytes", "blasts", "platelets")
get_auc <- function(y, p) if (length(unique(y)) < 2) NA_real_ else as.numeric(auc(roc(y, p, quiet = TRUE, direction = "<")))

# SMOTE until deaths / survivors = 0.5, then random undersampling of survivors until 0.9.
resample <- function(X, y, k = 5) {
  P <- X[y == 1, , drop = FALSE]; n_new <- ceiling(0.5 * sum(y == 0)) - nrow(P)
  if (n_new > 0) {
    Z <- scale(P, colMeans(X, na.rm = TRUE), apply(X, 2, sd, na.rm = TRUE) + 1e-9); Z[is.na(Z)] <- 0
    D <- as.matrix(dist(Z))
    X <- rbind(X, t(replicate(n_new, { i <- sample(nrow(P), 1); near <- order(D[i, ])[2:min(k + 1, nrow(P))]
      j <- near[sample(length(near), 1)]; P[i, ] + runif(1) * (P[j, ] - P[i, ]) })))
    y <- c(y, rep(1, n_new))
  }
  survivors <- which(y == 0); n <- floor(sum(y == 1) / 0.9)
  keep <- c(which(y == 1), if (length(survivors) > n) sample(survivors, n) else survivors)
  list(X = X[keep, , drop = FALSE], y = y[keep])
}
fit <- function(X, y, g) xgb.train(params = list(objective = "binary:logistic", max_depth = g$max_depth, eta = g$eta,
  subsample = 0.8, colsample_bytree = 0.8, nthread = 2), data = xgb.DMatrix(X, label = y), nrounds = g$nrounds, verbose = 0)
risk <- function(m, X) predict(m, xgb.DMatrix(X))
tune <- function(X, y, fold, grid, smote) {
  s <- sapply(seq_len(nrow(grid)), function(i) mean(sapply(unique(fold), function(k) {
    r <- list(X = X[fold != k, , drop = FALSE], y = y[fold != k]); if (smote) r <- resample(r$X, r$y)
    get_auc(y[fold == k], risk(fit(r$X, r$y, grid[i, ]), X[fold == k, , drop = FALSE])) }), na.rm = TRUE))
  grid[which.max(s), ]
}
stratified <- function(y, k = 5) { f <- integer(length(y)); for (v in 0:1) { i <- which(y == v); f[i] <- sample(rep_len(1:k, length(i))) }; f }
holdout <- function(y) unlist(lapply(0:1, function(v) { i <- which(y == v); sample(i, round(0.2 * length(i))) }))
pooled <- function(y, p, center) {
  s <- t(sapply(unique(center), function(g) { i <- center == g; if (sum(y[i]) < 2 || all(y[i] == 1)) return(c(NA, NA))
    r <- roc(y[i], p[i], quiet = TRUE, direction = "<"); a <- as.numeric(auc(r)); c(qlogis(a), sqrt(as.numeric(var(r))) / (a * (1 - a))) }))
  s <- s[is.finite(s[, 1]) & is.finite(s[, 2]) & s[, 2] > 0, , drop = FALSE]
  if (nrow(s) < 2) return(c(NA, NA, NA))
  r <- pool_random(s[, 1], s[, 2]); plogis(c(r$beta[1], r$ci.lb, r$ci.ub))
}
rows <- list()
add <- function(step, v, overall = NA) rows[[length(rows) + 1]] <<- data.frame(step = step, auc = v[1], low = v[2], high = v[3], overall_auc = overall)
quantiles <- function(x) quantile(x, c(.5, .025, .975), na.rm = TRUE, names = FALSE)

# A and B. One center -----------------------------------------------------------------------------------
GRID <- expand.grid(max_depth = c(2, 3, 4), eta = c(0.05, 0.1), nrounds = c(100, 300))
one <- d[d$center == args[2], ]; X1 <- as.matrix(one[CBC]); y1 <- one$death_30d
if (!length(y1)) stop("No patients in center ", args[2])
split_once <- function(y, leak) {
  if (leak) { r <- resample(X1, y); X <- r$X; y <- r$y; test <- holdout(y); r <- list(X = X[-test, ], y = y[-test])
  } else { X <- X1; test <- holdout(y); r <- list(X = X[-test, ], y = y[-test]) }
  g <- tune(r$X, r$y, stratified(r$y), GRID, !leak); if (!leak) r <- resample(r$X, r$y)
  get_auc(y[test], risk(fit(r$X, r$y, g), X[test, , drop = FALSE]))
}
set.seed(20261202)
s <- replicate(splits, c(split_once(y1, TRUE), split_once(sample(y1), TRUE), split_once(y1, FALSE)))
add("A. SMOTE before the split", quantiles(s[1, ])); add("A. The same, outcome shuffled", quantiles(s[2, ]))
add("B. Split before SMOTE", quantiles(s[3, ]))

# C. Applied to the other centers -------------------------------------------------------------------------
set.seed(20261202)
g <- tune(X1, y1, stratified(y1), GRID, TRUE); r <- resample(X1, y1); m <- fit(r$X, r$y, g)
o <- d[d$center != args[2], ]; p <- risk(m, as.matrix(o[CBC]))
add("C. Single-center model in the other centers", pooled(o$death_30d, p, o$center), get_auc(o$death_30d, p))

# D and E. Each center held out in turn ---------------------------------------------------------------------
GRID2 <- expand.grid(max_depth = c(2, 3), eta = c(0.03, 0.1), nrounds = c(100, 300))
held_out <- function(d, variables, smote, mortality = "none") {
  X <- as.matrix(d[variables]); y <- d$death_30d; p <- numeric(length(y))
  for (g in sort(unique(d$center))) {
    set.seed(20261202); test <- d$center == g; Z <- X
    if (mortality != "none") {
      rate <- tapply(y[!test], d$center[!test], mean); v <- numeric(length(y)); v[!test] <- rate[d$center[!test]]
      v[test] <- if (mortality == "observed") mean(y[test]) else mean(y[!test]); Z <- cbind(X, center_mortality = v)
    }
    Xt <- Z[!test, , drop = FALSE]; yt <- y[!test]; ct <- d$center[!test]
    h <- if (length(unique(ct)) >= 3) tune(Xt, yt, ct, GRID2, smote) else GRID2[1, ]
    r <- if (smote) resample(Xt, yt) else list(X = Xt, y = yt)
    p[test] <- risk(fit(r$X, r$y, h), Z[test, , drop = FALSE])
  }
  list(pooled(y, p, d$center), get_auc(y, p))
}
v <- held_out(d, c(CBC, "age", "cci"), FALSE); add("D. Each center held out, no SMOTE", v[[1]], v[[2]])
few <- d[d$center %in% chosen, ]
if (length(unique(few$center)) >= 3) for (k in c("none", "observed", "training")) {
  v <- held_out(few, EIGHT, TRUE, k)
  add(paste("E. Chosen centers; center mortality:", k), v[[1]], v[[2]])
}
rows <- do.call(rbind, rows); write.csv(rows, file.path(out, "08_step_by_step.csv"), row.names = FALSE); print(rows, digits = 3)
