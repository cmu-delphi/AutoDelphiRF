# The DelphiRF comparators of one origin, appended to `out`: Global DelphiRF (all locations and lags in
# one fit with location effects) and Naive DelphiRF (one fit per lag and location).

# ---------------------------------------------------------------------------
# Global fixed-effects Delphi-RF
# ---------------------------------------------------------------------------
# One penalized Delphi-RF fit over ALL fold rows with available target values -- every
# location and every lag together -- retaining additive location and lag
# effects:
#     Q_tau(Y* | x, i, l) = alpha_tau + gamma_{i,tau} + eta_{l,tau} + x' beta_tau.
#
# gamma_i enters as location indicator columns, one level dropped as the
# reference so they are not collinear with the intercept. eta_l is carried by
# Delphi-RF's own `inv_log_lag`, which is retained rather than replaced by a
# full set of per-lag indicators: those 11-14 extra dummies pushed the design
# to ~76-79 parameters against ~2,850 genuine training rows and quantreg's
# interior-point solve failed on 29 of 35 nhsn28 folds. `inv_log_lag` is a
# deterministic function of lag, so the two forms cannot coexist -- keeping it
# is the smooth-offset reading of the same additive lag effect.
#
# `revision_forecast` uses `test_lag_group` only to name the cached model, not
# to filter rows, so pooling is simply a matter of not subsetting.
add_fixed_effects <- function(train, test) {
  train <- as.data.frame(train); test <- as.data.frame(test)
  locations <- sort(unique(c(as.character(train$geo_value), as.character(test$geo_value))))
  columns <- character(0)
  if (length(locations) > 1L) {
    for (loc in locations[-1]) {
      name <- paste0("fe_loc_", make.names(loc))
      train[[name]] <- as.integer(as.character(train$geo_value) == loc)
      test[[name]] <- as.integer(as.character(test$geo_value) == loc)
      columns <- c(columns, name)
    }
  }
  list(train = train, test = test, columns = columns)
}

independent_design <- function(train, base_params, columns, response, anchors) {
  # Prune the pooled design to a full-rank set of columns.
  #
  # The redundancy is NOT confined to the location indicators. Pooling every
  # location makes Delphi-RF's own weekday indicators degenerate: nhsn28
  # reports on Wed/Fri only, so Wed_ref + Fri_ref is identically 1 and exactly
  # collinear with the intercept. A base-only pooled fit with 12 parameters
  # fails the same way a 67-parameter one does, so base covariates must be
  # eligible for pruning too.
  #
  # Rank selection runs on exactly the rows revision_forecast will fit:
  #   add_weights_related -> subset to selected columns -> drop_na
  candidates <- c(base_params, columns)
  prepared <- DelphiRF::add_weights_related(as.data.frame(train), anchors)
  selected <- unique(c("reference_date", "lag", "report_date", candidates,
                       "value_slope_diff", "value_7dav_diff", response))
  selected <- selected[selected %in% names(prepared)]
  frame <- prepared[stats::complete.cases(prepared[, selected, drop = FALSE]), , drop = FALSE]
  if (!nrow(frame)) return(candidates)
  ordered <- candidates[candidates %in% names(frame)]
  design <- cbind(`(intercept)` = 1, as.matrix(frame[, ordered, drop = FALSE]))
  decomposition <- qr(design, tol = 1e-7)
  if (decomposition$rank >= ncol(design)) return(ordered)
  kept <- colnames(design)[decomposition$pivot[seq_len(decomposition$rank)]]
  dropped <- setdiff(ordered, kept)
  if (length(dropped)) {
    message("  [Global DelphiRF] dropped ", length(dropped),
            " rank-deficient column(s): ", paste(head(dropped, 6), collapse = ", "),
            if (length(dropped) > 6) " ..." else "")
  }
  intersect(ordered, kept)
}

fit_global <- function(fold) {
  fe <- add_fixed_effects(training, testing)
  base_params <- model_params(fe$train)
  global_params <- independent_design(fe$train, base_params, fe$columns, target_column,
                                      anchors)
  z <- fit_one(fe$train, fe$test, "Global DelphiRF", fold, "all", "global",
               anchors = anchors, params_list = global_params)
  if (!is.null(z)) out[[length(out) + 1L]] <<- z
}

# The location-specific comparator (Naive) fits one model per lag
# and location, for every lag below the target lag: whole days, or whole weeks for
# weekly data. Training rows are the lag's own plus DelphiRF's usual pad of one day
# on each side (lag_pad = 1). Pooling lags is left to experiment scripts.
naive_test_lags <- function(schedule, temporal_resol) {
  seq(0L, as.integer(schedule$target_lag[[1]]) - 1L,
      by = if (temporal_resol == "weekly") 7L else 1L)
}

fit_naive <- function(fold) {
  for (test_lag in test_lags) {
    group <- as.character(test_lag)
    train_group <- training[lag >= test_lag - 1L & lag <= test_lag + 1L]
    test_group <- testing[lag == test_lag]
    if (!nrow(test_group)) next
    for (geo in sort(unique(as.character(test_group$geo_value)))) {
      test_geo <- test_group[geo_value == geo]
      local_train <- train_group[geo_value == geo]

      z <- fit_one(local_train, test_geo, "Naive DelphiRF", fold, group, paste0("local_", geo),
                   anchors = anchors)
      if (!is.null(z)) out[[length(out) + 1L]] <<- z
    }
  }
}
