# Functions for the mixed-effects logistic models with restricted cubic splines (3 knots).
suppressPackageStartupMessages({ library(lme4); library(mice) })

transform_of <- c(age = "identity", hemoglobin = "identity", wbc = "log", neutrophils = "log_plus_1",
                  platelets = "log", ldh = "log")
transform_value <- function(x, how) switch(how, identity = x, log = log(x), log_plus_1 = log(x + 1))

read_patients <- function(path) {
  d <- read.csv(path)
  d$center <- factor(d$center)
  for (v in intersect(names(transform_of), names(d))) d[[paste0("t_", v)]] <- transform_value(d[[v]], transform_of[[v]])
  d
}

# Nonlinear term of a restricted cubic spline with 3 knots.
spline_term <- function(x, k) {
  pos3 <- function(u) pmax(u, 0)^3
  (pos3(x - k[1]) - pos3(x - k[2]) * (k[3] - k[1]) / (k[3] - k[2]) +
     pos3(x - k[3]) * (k[2] - k[1]) / (k[3] - k[2])) / (k[3] - k[1])^2
}

# Knots: 10th, 50th and 90th percentiles of the training data. With round_knots, they are rounded to
# 2 significant digits on the original scale, so that no knot is the exact value of a patient.
find_knots <- function(d, variables, round_knots = FALSE) sapply(variables, function(v) {
  if (round_knots) transform_value(signif(quantile(d[[v]], c(.1, .5, .9), na.rm = TRUE, names = FALSE), 2), transform_of[[v]])
  else quantile(d[[paste0("t_", v)]], c(.1, .5, .9), na.rm = TRUE, names = FALSE)
}, simplify = FALSE)

# Design with one column per linear term and, if knots are given, one per nonlinear term.
design <- function(d, variables, knots = NULL) {
  X <- d[paste0("t_", variables)]; names(X) <- variables
  for (v in names(knots)) X[[paste0(v, "_nonlinear")]] <- spline_term(X[[v]], knots[[v]])
  X
}

fit_mixed <- function(d, variables, knots = NULL) {
  X <- design(d, variables, knots)
  glmer(reformulate(c(names(X), "(1 | center)"), "death_30d"), data = cbind(d[c("death_30d", "center")], X),
        family = binomial, control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
}

# Linear predictor for a center that was not in the training data (random intercept = 0).
linear_predictor <- function(coefficients, d, variables, knots = NULL)
  as.vector(cbind(1, as.matrix(design(d, variables, knots))) %*% coefficients)

# Multiple imputation of the blood count (predictive mean matching). In training data, the outcome and the center
# help to impute; in the held-out center they are not used.
impute <- function(d, variables, m, training) {
  columns <- c(if (training) "death_30d", paste0("t_", variables), if (training) "center")
  x <- d[columns]
  if (!anyNA(x)) return(rep(list(d), m))
  if (training) { x$death_30d <- factor(x$death_30d); x$center <- droplevels(x$center) }
  method <- make.method(x); method[!startsWith(names(method), "t_")] <- ""
  filled <- mice(x, m = m, maxit = 20, method = method, printFlag = FALSE, seed = 20261202)
  lapply(seq_len(m), function(i) { d[paste0("t_", variables)] <- complete(filled, i)[paste0("t_", variables)]; d })
}

cores <- function() if (.Platform$OS.type == "windows") 1L else parallel::detectCores()
