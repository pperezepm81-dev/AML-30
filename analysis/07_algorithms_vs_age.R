# Does any algorithm predict better than age alone in a new center?
# Internal-external cross-validation with tuning inside the training centers, for four sets of predictors.
# In each set, every algorithm and age alone use the same patients. The AUC difference is calculated within the
# held-out center (bootstrap standard error) and pooled by random-effects meta-analysis.
#
# Usage: Rscript 07_algorithms_vs_age.R data.csv [output folder] [set numbers, for example 1,2; default all]
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1")
source(file.path(here, "mixed_model_functions.R"))
suppressPackageStartupMessages({ library(pROC); library(metafor); library(glmnet); library(ranger); library(e1071)
  library(lightgbm); library(xgboost) })
args <- commandArgs(TRUE)
out <- if (length(args) > 1) args[2] else "results"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
# Random-effects meta-analysis (REML, Knapp-Hartung). If the search does not converge, it is repeated with smaller steps.
pool_random <- function(y, se) tryCatch(rma(yi = y, sei = se, method = "REML", test = "knha"), error = function(e)
  rma(yi = y, sei = se, method = "REML", test = "knha", control = list(stepadj = 0.25, maxiter = 10000)))
d <- read.csv(args[1])
d$log_wbc <- log(d$wbc); d$log_neutrophils <- log(d$neutrophils + 1); d$log_platelets <- log(d$platelets)
d$log_ldh <- log(d$ldh); d$log_creatinine <- log(d$creatinine)
sets <- list(
  "Age and blood count" = c("age", "hemoglobin", "log_wbc", "log_neutrophils", "log_platelets"),
  "Age and LDH" = c("age", "log_ldh"),
  "Age, LDH, creatinine, and prothrombin activity" = c("age", "log_ldh", "log_creatinine", "prothrombin_activity"),
  "The previous set plus red cell indices" = c("age", "log_ldh", "log_creatinine", "prothrombin_activity", "mcv", "mchc", "mch", "rdw"))
if (length(args) > 2) sets <- sets[as.integer(strsplit(args[3], ",")[[1]])]

get_auc <- function(y, p) if (length(unique(y)) < 2) NA_real_ else as.numeric(auc(roc(y, p, quiet = TRUE, direction = "<")))

# Inner folds made of whole centers, balanced by number of deaths; each needs at least 2 deaths.
inner_folds <- function(y, center, K = 4L) {
  deaths <- tapply(y, center, sum); o <- names(sort(deaths, decreasing = TRUE)); K <- min(K, length(o))
  block <- setNames(rep_len(seq_len(K), length(o)), o)
  f <- lapply(seq_len(K), function(k) which(center %in% names(block)[block == k]))
  f[sapply(f, function(i) sum(y[i]) >= 2 && length(i) > 5)]
}
# Best row of a tuning grid; fit(i, X, y) returns a prediction function.
tune <- function(X, y, center, grid, fit) {
  folds <- inner_folds(y, center); if (length(folds) < 2) stop("too few deaths to tune")
  s <- sapply(seq_len(nrow(grid)), function(i) mean(sapply(folds, function(k)
    get_auc(y[k], fit(grid[i, ], X[-k, , drop = FALSE], y[-k])(X[k, , drop = FALSE]))), na.rm = TRUE))
  fit(grid[which.max(s), ], X, y)
}
mixed <- function(variables) function(X, y, center) {
  k <- lapply(setNames(variables, variables), function(v) quantile(X[, v], c(.1, .5, .9), names = FALSE))
  basis <- function(X) { B <- as.data.frame(X[, variables, drop = FALSE])
    for (v in variables) B[[paste0(v, "_nonlinear")]] <- spline_term(X[, v], k[[v]]); B }
  B <- basis(X)
  f <- glmer(reformulate(c(names(B), "(1 | center)"), "y"), data = cbind(B, y = y, center = factor(center)),
             family = binomial, control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
  function(N) plogis(as.vector(cbind(1, as.matrix(basis(N))) %*% fixef(f)))
}
elastic_net <- function(X, y, center) {
  folds <- inner_folds(y, center); id <- integer(length(y)); for (k in seq_along(folds)) id[folds[[k]]] <- k
  use <- id > 0; best <- NULL
  for (a in c(0, 0.5, 1)) {
    cv <- try(cv.glmnet(X[use, ], y[use], family = "binomial", alpha = a, foldid = id[use], type.measure = "auc"), silent = TRUE)
    if (!inherits(cv, "try-error") && (is.null(best) || max(cv$cvm, na.rm = TRUE) > best$s))
      best <- list(s = max(cv$cvm, na.rm = TRUE), a = a, l = cv$lambda.min)
  }
  f <- glmnet(X, y, family = "binomial", alpha = best$a, lambda = best$l)
  function(N) as.numeric(predict(f, N, type = "response"))
}
random_forest <- function(X, y, center) tune(X, y, center,
  expand.grid(mtry = unique(pmax(1, round(c(.3, .5, .8) * ncol(X)))), node = c(5, 15)), function(g, X, y) {
    f <- ranger(x = X, y = factor(y), probability = TRUE, num.trees = 500, mtry = g$mtry, min.node.size = g$node, seed = 1, num.threads = 1)
    function(N) predict(f, N, num.threads = 1)$predictions[, "1"] })
support_vector <- function(X, y, center) {
  m <- colMeans(X); s <- apply(X, 2, sd); s[s == 0] <- 1
  f <- tune(scale(X, m, s), y, center, expand.grid(cost = c(0.1, 1, 10), gamma = c(0.5, 1, 2) / ncol(X)), function(g, X, y) {
    f <- svm(X, factor(y), kernel = "radial", probability = TRUE, cost = g$cost, gamma = g$gamma,
             class.weights = c("0" = 1, "1" = sum(y == 0) / max(sum(y == 1), 1)))
    function(N) attr(predict(f, N, probability = TRUE), "probabilities")[, "1"] })
  function(N) f(scale(N, m, s))
}
light_gbm <- function(X, y, center) tune(X, y, center,
  expand.grid(leaves = c(4, 8), rate = c(0.01, 0.05), min_leaf = c(5, 20)), function(g, X, y) {
    f <- lgb.train(list(objective = "binary", num_leaves = g$leaves, learning_rate = g$rate, min_data_in_leaf = g$min_leaf,
                        feature_fraction = 0.6, bagging_fraction = 0.8, bagging_freq = 1, lambda_l2 = 5, verbosity = -1L,
                        num_threads = 1L), lgb.Dataset(X, label = y), nrounds = 300, verbose = -1L)
    function(N) predict(f, N) })
xg_boost <- function(X, y, center) {
  folds <- inner_folds(y, center); D <- xgb.DMatrix(X, label = y); best <- NULL
  grid <- expand.grid(max_depth = c(2, 3), eta = c(0.01, 0.05), min_child_weight = c(1, 5))
  for (i in seq_len(nrow(grid))) {
    p <- c(list(objective = "binary:logistic", eval_metric = "auc", subsample = 0.8, colsample_bytree = 0.8, gamma = 1,
                lambda = 5, nthread = 1), as.list(grid[i, ]))
    e <- as.data.frame(xgb.cv(params = p, data = D, nrounds = 600, folds = folds, early_stopping_rounds = 50, verbose = 0)$evaluation_log)
    s <- e[[grep("test.*auc.*mean", names(e))[1]]]
    if (is.null(best) || max(s) > best$s) best <- list(s = max(s), p = p, n = max(which.max(s), 10))
  }
  f <- xgb.train(params = best$p, data = D, nrounds = best$n, verbose = 0)
  function(N) predict(f, xgb.DMatrix(N))
}
pool <- function(value, se, back = identity) {
  ok <- is.finite(value) & is.finite(se) & se > 0
  if (sum(ok) < 3) return(c(NA, NA, NA, sum(ok)))
  r <- pool_random(value[ok], se[ok])
  c(back(c(r$beta[1], r$ci.lb, r$ci.ub)), sum(ok))
}

results <- list()
for (name in names(sets)) {
  v <- sets[[name]]; q <- d[complete.cases(d[v]), ]; X <- as.matrix(q[v]); y <- q$death_30d; center <- as.character(q$center)
  learners <- list("Age alone" = mixed("age"), "Mixed logistic regression" = mixed(v), "Elastic net" = elastic_net,
                   "Random forest" = random_forest, "SVM" = support_vector, "LightGBM" = light_gbm, "XGBoost" = xg_boost)
  P <- sapply(learners, function(learn) {
    folds <- parallel::mclapply(unique(center), function(g) { set.seed(20261202); i <- center == g
      tryCatch(as.numeric(learn(X[!i, , drop = FALSE], y[!i], center[!i])(X[i, , drop = FALSE])), error = function(e) rep(NA_real_, sum(i)))
    }, mc.cores = cores(), mc.preschedule = FALSE)
    p <- numeric(length(y)); for (j in seq_along(folds)) p[center == unique(center)[j]] <- folds[[j]]; p })
  set.seed(20261202)
  for (a in colnames(P)) {
    s <- t(sapply(unique(center), function(g) {
      i <- which(center == g); n1 <- sum(y[i]); n0 <- length(i) - n1; z <- rep(NA_real_, 6)
      if (n1 == 0 || n0 == 0 || anyNA(P[i, a])) return(z)
      if (n1 >= 2) { r <- roc(y[i], P[i, a], quiet = TRUE, direction = "<"); A <- as.numeric(auc(r))
        z[1:2] <- c(qlogis(A), sqrt(as.numeric(var(r))) / (A * (1 - A)))
        if (a != "Age alone") { difference <- function(k) get_auc(y[k], P[k, a]) - get_auc(y[k], P[k, "Age alone"])
          z[3:4] <- c(difference(i), sd(replicate(200, difference(c(sample(i[y[i] == 1], replace = TRUE), sample(i[y[i] == 0], replace = TRUE)))))) } }
      lp <- qlogis(pmin(pmax(P[i, a], 1e-6), 1 - 1e-6)); f <- suppressWarnings(glm(y[i] ~ lp, family = binomial))
      if (f$converged && nrow(summary(f)$coefficients) == 2) z[5:6] <- summary(f)$coefficients[2, 1:2]
      z }))
    r <- c(pool(s[, 1], s[, 2], plogis), pool(s[, 3], s[, 4])[1:3], pool(s[, 5], s[, 6])[1:3])
    names(r) <- c("auc", "auc_low", "auc_high", "centers_auc", "difference", "difference_low", "difference_high", "slope", "slope_low", "slope_high")
    results[[length(results) + 1]] <- data.frame(predictors = name, algorithm = a, patients = length(y), deaths = sum(y), t(r))
  }
  cat(name, "done\n")
}
results <- do.call(rbind, results)
write.csv(results, file.path(out, "07_algorithms_vs_age.csv"), row.names = FALSE)
print(results, digits = 3)
