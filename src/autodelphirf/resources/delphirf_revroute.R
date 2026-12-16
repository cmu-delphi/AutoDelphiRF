# RevRoute DelphiRF fitting of one origin: the learned pools of the origin's RevRoute pooling, each
# fitted once. Training and test rows (`training`, `testing`) and the recency anchors (`anchors`) are
# the origin's, set by the fold loop of train_delphirf.R; predictions are appended to `out`.

# Per-quantile pools (BV-Pinball-Q): every distinct learned pool of the origin is fitted in one
# revision_forecast_multi() call -- in batches when county mode runs batched fits
# (models/batched_fit.py) -- with the arguments of fit_policy_args(), as a single fit gets them.
fit_revroute_quantile_pools <- function(fold) {
  # Per-quantile pools. Each distinct learned pool (same learned members, hence
  # the same training rows) is fitted once, with every quantile whose partition
  # contains it plus the median, which DelphiRF requires. The tasks a pool serves
  # (learned members plus test tasks missing from that quantile's partition) can
  # differ between quantiles; the fit forecasts their union and each quantile keeps
  # only its own tasks.
  pool_cutoff <- as.Date(schedule$test_date[[fold]])
  fp_all <- if ("cutoff" %in% names(pool_assignments)) {
    pool_assignments[as.Date(cutoff) == pool_cutoff]
  } else {
    pool_assignments[pool_assignments[["fold"]] == fold]
  }
  if (!nrow(fp_all)) stop("No RevRoute task pools for fold ", fold)
  test_tasks <- unique(testing[, .(geo_value = as.character(geo_value), lag = as.integer(lag))])
  specs <- list()
  for (pool_tau in pool_taus) {
    fold_pools <- fp_all[abs(tau - pool_tau) < 1e-9, .(geo_value, lag, pool, threshold)]
    learned_pools <- copy(fold_pools)
    missing_tasks <- test_tasks[!fold_pools, on = .(geo_value, lag)]
    if (nrow(missing_tasks)) {
      # Same choice as the single-partition path: same location, nearest
      # lag, first row on ties; a new location takes the nearest lag overall.
      fp <- copy(fold_pools)[, row_id := .I]
      cand <- merge(missing_tasks, fp, by = "geo_value", suffixes = c("", ".pool"),
                    allow.cartesian = TRUE)
      cand[, d := abs(lag.pool - lag)]
      setorder(cand, geo_value, lag, d, row_id)
      chosen <- cand[, .SD[1L], by = .(geo_value, lag)][, .(geo_value, lag, pool, threshold)]
      rest <- missing_tasks[!chosen, on = .(geo_value, lag)]
      rest_rows <- lapply(seq_len(nrow(rest)), function(i) {
        task <- rest[i]
        pick <- fold_pools[which.min(abs(fold_pools$lag - task$lag))]
        data.table(geo_value = task$geo_value, lag = task$lag, pool = pick$pool,
                   threshold = pick$threshold)
      })
      fold_pools <- unique(rbindlist(c(list(fold_pools, chosen), rest_rows), fill = TRUE),
                           by = c("geo_value", "lag"))
    }
    lk <- learned_pools[order(geo_value, lag),
                        .(learned_key = paste(geo_value, lag, sep = ":", collapse = ",")), by = pool]
    ak <- fold_pools[order(geo_value, lag),
                     .(assigned_key = paste(geo_value, lag, sep = ":", collapse = ",")), by = pool]
    keys <- merge(ak, lk, by = "pool", all.x = TRUE)
    for (i in seq_len(nrow(keys))) {
      key <- keys$learned_key[i]
      pid <- keys$pool[i]
      if (is.null(specs[[key]])) {
        specs[[key]] <- list(
          learned = learned_pools[pool == pid, .(geo_value, lag)],
          label = paste0("revroute_", pid, "_t", pool_tau), taus = numeric(0),
          served = list(), served_key = character(0))
      }
      specs[[key]]$taus <- c(specs[[key]]$taus, pool_tau)
      specs[[key]]$pairs <- c(specs[[key]]$pairs, paste(format(pool_tau, scientific = FALSE, trim = TRUE), pid))
      specs[[key]]$served[[length(specs[[key]]$served) + 1L]] <- fold_pools[pool == pid, .(geo_value, lag)]
      specs[[key]]$served_key <- c(specs[[key]]$served_key, keys$assigned_key[i])
    }
  }
  # Weights once per origin: add_weights_related is row-wise, so weighting
  # the whole training frame gives every row the value a per-pool call would.
  # Rows keyed by (geo_value, lag) give each pool's rows in the order of
  # merge(training, members).
  w_key <- as.data.table(DelphiRF::add_weights_related(as.data.frame(training), anchors))
  # Preserve the pre-key row order for the two sparse-pool fallbacks.  The
  # previous implementation selected those rows before mapping them into the
  # keyed table; keeping two integer vectors retains that exact fit order
  # without retaining a second copy of the weighted training table.
  original_lag <- w_key$lag[]
  w_key[, .original_row := .I]
  setkeyv(w_key, c("geo_value", "lag"))
  pos_in_key <- integer(nrow(w_key))
  pos_in_key[w_key$.original_row] <- seq_len(nrow(w_key))
  w_key[, .original_row := NULL]
  # model_params() reads only lag and the calendar indicators.
  mp_cols <- c("lag", names(w_key)[is_calendar_indicator(names(w_key))])
  t_key <- copy(testing)[, .row_t := .I]
  setkeyv(t_key, c("geo_value", "lag"))
  origin_key <- format(as.Date(schedule$test_date[[fold]]), "%Y%m%d")
  method <- "RevRoute DelphiRF"; group <- "pool"
  jobs <- list(); fit_specs <- list()
  latest_origin <- identical(as.integer(fold),
                             as.integer(if (is.na(latest_fold)) max(fold_ids) else latest_fold))
  n_skipped_train_only <- 0L
  for (sp in specs) {
    if (batch_mode && !any(sp$pairs %in% batch_pairs)) next
    fit_taus <- sort(unique(c(sp$taus, 0.5)))
    members <- unique(sp$learned)
    setorderv(members, c("geo_value", "lag"))
    train_rows <- w_key[members, on = c("geo_value", "lag"), nomatch = NULL, which = TRUE]
    # Every task this fit serves at any of its quantiles.
    sp$assigned <- unique(rbindlist(sp$served)[, .(geo_value, lag)])
    assigned <- copy(sp$assigned)
    setorderv(assigned, c("geo_value", "lag"))
    test_rows <- t_key[assigned, on = c("geo_value", "lag"), nomatch = NULL]$.row_t
    pool_test <- testing[test_rows]
    setcolorder(pool_test, c("geo_value", "lag"))
    train_only <- !nrow(pool_test)
    # A pool with no test rows forecasts nothing here. Its model is needed only
    # if a later release can still be forecast from this origin, which is true
    # only of the latest origin of the run (the deployed one; an update runs
    # just that origin). Earlier origins skip these fits.
    if (train_only && (!latest_origin || !keep_models)) {
      n_skipped_train_only <- n_skipped_train_only + 1L; next
    }
    # Fewer than 10 rows from the learned members: widen to every training row at the lags
    # assigned to this fit (learned members and attached test tasks), whether or not each of
    # those lags has a test row at this origin; then, if still sparse, to all rows.
    fallback_lags <- unique(sp$assigned$lag)
    if (length(train_rows) < 10L) {
      if (batch_mode && !batch_complete && !any(sp$pairs %in% fallback_ok_pairs))
        stop("batch: fit ", sp$label, " widens to its lags, whose tasks this batch did not load")
      train_rows <- pos_in_key[which(original_lag %in% fallback_lags)]
    }
    if (length(train_rows) < 10L) {
      if (batch_mode && !batch_complete)
        stop("batch: fit ", sp$label, " widens to every training row, which this batch did not load")
      train_rows <- pos_in_key[seq_along(original_lag)]
    }
    pool_train <- w_key[train_rows, ..mp_cols]
    # revision_forecast takes a test frame even when predictions are
    # disabled; a training row (all columns) supplies it and is never forecast.
    test <- if (train_only) w_key[train_rows[1L]] else pool_test
    if (nrow(pool_train) < 10L) {
      record_failure(method, fold, group, sp$label, if (train_only) 0L else nrow(test),
                     paste0("fewer than 10 training rows (", nrow(pool_train), ")"), train_only)
      next
    }
    # As fit_one(): the test rows DelphiRF will keep, to map predictions back.
    test_meta <- data.frame(
      geo_value = as.character(test$geo_value), reference_date = test$reference_date,
      report_date = test$report_date, lag = test$lag, target_date = test$target_date,
      stringsAsFactors = FALSE)
    alignment_params <- model_params(pool_train)
    alignment_test <- as.data.frame(test)
    alignment_columns <- unique(c(alignment_params, offset_column, "reference_date", "lag", "report_date"))
    alignment_columns <- alignment_columns[alignment_columns %in% names(alignment_test)]
    aligned_test <- test[stats::complete.cases(alignment_test[, alignment_columns, drop = FALSE]), ]
    basic_columns <- c("reference_date", "lag", "report_date")
    basic_aligned_test <- test[stats::complete.cases(as.data.frame(test)[, basic_columns, drop = FALSE]), ,
                               drop = FALSE]
    alignment_keys <- c("geo_value", basic_columns)
    aligned_test <- as.data.frame(aligned_test)[, alignment_keys, drop = FALSE]
    basic_aligned_test <- as.data.frame(basic_aligned_test)[, alignment_keys, drop = FALSE]
    key <- paste(method, "origin", origin_key, "g", gsub("-", "_", group),
                 "p", make.names(sp$label), sep = "_")
    # Quantiles that serve the same tasks share one output frame (with no missing
    # tasks, all of the fit's quantiles do).
    served_groups <- lapply(split(seq_along(sp$taus), factor(sp$served_key, levels = unique(sp$served_key))),
                            function(j) list(taus = sp$taus[j], tasks = sp$served[[j[1L]]]))
    jobs[[length(jobs) + 1L]] <- list(
      taus = sp$taus, served_groups = served_groups, fit_taus = fit_taus, train_only = train_only,
      n_test = nrow(test),
      pool_id = sp$label, test_meta = test_meta, aligned_test = aligned_test,
      basic_aligned_test = basic_aligned_test)
    fit_specs[[length(fit_specs) + 1L]] <- list(
      train_rows = train_rows, test_rows = if (train_only) integer(0) else test_rows,
      taus = fit_taus, params_list = alignment_params, geo = key,
      test_lag_group = group, make_predictions = !train_only)
  }
  rm(original_lag, pos_in_key)
  # All keyed lookups are complete. DelphiRF's multi-fit path reads only the union of model,
  # response, date and fitting-contract columns; remove everything else by reference before the
  # table crosses the fitting boundary.
  fit_params <- unique(unlist(lapply(fit_specs, function(sp) sp$params_list), use.names = FALSE))
  # geo_value, log1p_scale and upper_bound let DelphiRF check that each location is
  # forecast on the scale and bound its training rows were prepared with, and
  # record them in the model's fitting contract.
  fit_train_columns <- intersect(names(w_key), unique(c(
    "geo_value", "reference_date", "lag", "report_date", "target_date", target_column,
    offset_column, "value_slope_diff", "value_7dav_diff", "target_lag", "ref_7dav_value",
    "ref_slope_value", "log1p_scale", "upper_bound", fit_params)))
  drop_train_columns <- setdiff(names(w_key), fit_train_columns)
  if (length(drop_train_columns)) w_key[, (drop_train_columns) := NULL]
  fit_test_columns <- intersect(names(testing), unique(c(
    "geo_value", "reference_date", "lag", "report_date", target_column, offset_column,
    "log1p_scale", "upper_bound", fit_params)))
  if (identical(requested_methods, "RevRoute DelphiRF")) {
    testing_fit <- testing
    drop_test_columns <- setdiff(names(testing_fit), fit_test_columns)
    if (length(drop_test_columns)) testing_fit[, (drop_test_columns) := NULL]
    rm("testing", envir = globalenv())
  } else {
    testing_fit <- testing[, ..fit_test_columns]
  }
  # Dropping data.table's class by reference avoids another complete conversion copy.
  setDF(w_key)
  setDF(testing_fit)
  if (identical(requested_methods, "RevRoute DelphiRF")) {
    rm("training", envir = globalenv())
    rm(list = intersect(c("t_key", "pool_train", "pool_test", "test", "fp_all", "specs"), ls()))
    if (length(fold_ids) == 1L) rm("pool_assignments", envir = globalenv())
    invisible(gc(FALSE))
  }
  results <- if (length(fit_specs)) do.call(forecast_specs, c(list(
    train_data = w_key, test_data = testing_fit, specs = fit_specs, n_cores = fit_cores),
    fit_policy_args(method, fold, multi = TRUE))) else list()
  for (i in seq_along(jobs)) {
    jb <- jobs[[i]]; result <- results[[i]]
    experiment_taus <<- jb$fit_taus  # collect_predictions() reads the taus of this fit
    if (inherits(result, "error")) {
      result <- record_failure(method, fold, group, jb$pool_id, if (jb$train_only) 0L else jb$n_test,
                               conditionMessage(result), jb$train_only)
    }
    if (jb$train_only) next
    dropped <- attr(result, "dropped_test_rows")
    if (!is.null(dropped) && nrow(dropped)) record_dropped(dropped, method, fold, group, jb$pool_id)
    if (is.null(result) || !nrow(result)) next
    z <- tryCatch(collect_predictions(
      result, list(feature_complete = jb$aligned_test, basic_complete = jb$basic_aligned_test),
      jb$test_meta, method, fold),
      error = function(e) record_failure(method, fold, group, jb$pool_id, jb$n_test,
                                         conditionMessage(e), FALSE))
    if (is.null(z)) next
    if (length(jb$served_groups) == 1L) {
      out[[length(out) + 1L]] <<- keep_tau(z, jb$taus)
    } else {
      z <- as.data.table(z)
      for (grp in jb$served_groups) {
        tasks <- unique(grp$tasks[, .(geo_value = as.character(geo_value), lag = as.integer(lag))])
        zg <- z[tasks, on = .(geo_value, lag), nomatch = NULL]
        if (nrow(zg)) out[[length(out) + 1L]] <<- keep_tau(zg, grp$taus)
      }
    }
  }
  if (n_skipped_train_only) {
    message("  fold ", fold, ": skipped ", n_skipped_train_only,
            " pool fit(s) without test rows (only the latest origin keeps them)")
  }
  experiment_taus <<- all_taus
}

# One pool partition (pool files without a quantile column): one revision_forecast() call per pool.
fit_revroute_partition <- function(fold) {
  if (is.null(pool_assignments)) {
    stop("RevRoute DelphiRF requires --revroute-pools generated by the RevRoute stage.")
  }
  pool_cutoff <- as.Date(schedule$test_date[[fold]])
  fold_pools <- if ("cutoff" %in% names(pool_assignments)) {
    pool_assignments[as.Date(cutoff) == pool_cutoff]
  } else {
    pool_assignments[pool_assignments[["fold"]] == fold]
  }
  if (!nrow(fold_pools)) stop("No RevRoute task pools for fold ", fold)
  test_tasks <- unique(testing[, .(geo_value = as.character(geo_value), lag = as.integer(lag))])
  learned_pools <- copy(fold_pools)
  missing_tasks <- test_tasks[!fold_pools, on = .(geo_value, lag)]
  if (nrow(missing_tasks)) {
    fallback_rows <- lapply(seq_len(nrow(missing_tasks)), function(i) {
      task <- missing_tasks[i]
      candidates <- fold_pools[geo_value == task$geo_value]
      if (!nrow(candidates)) candidates <- fold_pools
      chosen <- candidates[which.min(abs(lag - task$lag))]
      data.table(geo_value = task$geo_value, lag = task$lag, pool = chosen$pool,
                 threshold = chosen$threshold)
    })
    fold_pools <- unique(rbindlist(c(list(fold_pools), fallback_rows), fill = TRUE),
                         by = c("geo_value", "lag"))
  }
  # Training rows come from learned pool members only (A.2.2: assigning an
  # unrepresented task does not change the learned pools).
  train_pooled <- merge(training, learned_pools[, .(geo_value, lag, pool)],
                        by = c("geo_value", "lag"), all.x = FALSE, all.y = FALSE)
  test_pooled <- merge(testing, fold_pools[, .(geo_value, lag, pool)],
                       by = c("geo_value", "lag"), all.x = FALSE, all.y = FALSE)
  for (pool_id in sort(unique(test_pooled$pool))) {
    pool_train <- train_pooled[pool == pool_id]
    pool_test <- test_pooled[pool == pool_id]
    if (nrow(pool_train) < 10L) pool_train <- training[lag %in% unique(pool_test$lag)]
    if (nrow(pool_train) < 10L) pool_train <- training
    z <- fit_one(pool_train, pool_test, "RevRoute DelphiRF", fold, "pool",
                 paste0("revroute_", pool_id), anchors = anchors)
    if (!is.null(z)) out[[length(out) + 1L]] <<- z
  }
  # A real-time origin must leave a complete model set behind. Some learned
  # pools have no forecast row in the archive yet; train those pools now so
  # a later release can remain prediction-only instead of fitting a model
  # after the origin at which its parameters were supposed to be frozen.
  untested_pools <- if (keep_models) setdiff(sort(unique(fold_pools$pool)),
                                             sort(unique(test_pooled$pool))) else integer(0)
  for (pool_id in untested_pools) {
    pool_train <- train_pooled[pool == pool_id]
    pool_lags <- unique(fold_pools[pool == pool_id]$lag)
    if (nrow(pool_train) < 10L) pool_train <- training[lag %in% pool_lags]
    if (nrow(pool_train) < 10L) pool_train <- training
    # revision_forecast takes a test frame even when predictions are
    # disabled; a training row supplies it and is never forecast.
    fit_one(pool_train, pool_train[1], "RevRoute DelphiRF", fold, "pool",
            paste0("revroute_", pool_id), anchors = anchors, train_only = TRUE)
  }
}
