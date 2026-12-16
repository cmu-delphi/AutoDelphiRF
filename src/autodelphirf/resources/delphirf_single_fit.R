# Single-fit execution: one DelphiRF::revision_forecast() call (Naive and Global DelphiRF, and RevRoute's
# single-partition pools), with its failures and unforecast test rows recorded rather than fatal. The
# DelphiRF arguments come from fit_policy_args() (delphirf_fit_policy.R), as for the multi-fit path.

fit_failures <- list()
record_failure <- function(method, fold, group, pool_id, test_rows, reason, train_only) {
  fit_failures[[length(fit_failures) + 1L]] <<- data.frame(
    method = method, fold = as.integer(fold), group = as.character(group),
    pool_id = as.character(pool_id), expected_test_rows = as.integer(test_rows),
    error = reason, kind = if (train_only) "train_only" else "prediction",
    stringsAsFactors = FALSE)
  message("  [", method, " fold ", fold, " group ", group, " geo ", pool_id, "] ",
          if (train_only) "train-only fit failed: " else "fit failed: ", reason)
  NULL
}

# Test rows DelphiRF could not forecast because a predictor is missing (for
# example a lagged feature whose earlier reference date has no report). They
# are recorded next to the fit failures rather than lost silently.
dropped_test_rows <- list()
record_dropped <- function(dropped, method, fold, group, pool_id) {
  dropped <- as.data.frame(dropped)
  dropped_test_rows[[length(dropped_test_rows) + 1L]] <<- data.frame(
    method = method,
    fold = if ("fold_id" %in% names(schedule)) schedule$fold_id[[fold]] else fold,
    cutoff = as.Date(schedule$test_date[[fold]]), group = as.character(group),
    pool_id = as.character(pool_id), dropped, stringsAsFactors = FALSE)
}

fit_one <- function(train, test, method, fold, group, pool_id, anchors,
                    params_list = NULL, train_only = FALSE) {
  if (!nrow(test)) return(NULL)
  if (nrow(train) < 10L) {
    return(record_failure(method, fold, group, pool_id, if (train_only) 0L else nrow(test),
                          paste0("fewer than 10 training rows (", nrow(train), ")"), train_only))
  }
  test_meta <- data.frame(
    geo_value = as.character(test$geo_value), reference_date = test$reference_date,
    report_date = test$report_date, lag = test$lag, target_date = test$target_date,
    stringsAsFactors = FALSE
  )
  # DelphiRF's recency weights compare each training row with its location's
  # reporting context at this origin (one anchor per location and lag).
  train <- DelphiRF::add_weights_related(as.data.frame(train), anchors)
  # Reproduce revision_forecast()'s test-row completeness filter before the
  # call. DelphiRF intentionally omits rows whose predictors are unavailable,
  # and its returned frame omits geo_value. Keeping the exact surviving rows
  # here lets pooled predictions be mapped back to locations without treating
  # an ordinary unavailable forecast as a fatal row-count mismatch.
  alignment_params <- params_list
  if (is.null(alignment_params)) {
    alignment_params <- model_params(train)
  }
  alignment_test <- as.data.frame(test)
  alignment_columns <- unique(c(alignment_params, offset_column, "reference_date", "lag", "report_date"))
  alignment_columns <- alignment_columns[alignment_columns %in% names(alignment_test)]
  aligned_test <- test[stats::complete.cases(alignment_test[, alignment_columns, drop = FALSE]), ]
  basic_columns <- c("reference_date", "lag", "report_date")
  basic_test <- as.data.frame(test)[, basic_columns, drop = FALSE]
  basic_aligned_test <- test[
    stats::complete.cases(basic_test), , drop = FALSE]
  # Calendar origin, rather than the schedule row number, is the stable model
  # identity across an archive that grows over time.
  origin_key <- format(as.Date(schedule$test_date[[fold]]), "%Y%m%d")
  key <- paste(method, "origin", origin_key, "g", gsub("-", "_", group),
               "p", make.names(pool_id), sep = "_")
  result <- tryCatch(
    do.call(DelphiRF::revision_forecast, c(list(
      train_data = as.data.frame(train), test_data = as.data.frame(test),
      params_list = alignment_params, taus = experiment_taus,
      test_lag_group = group, geo = key,
      # A train-only fit saves the model without forecasting.
      make_predictions = !train_only
    ), fit_policy_args(method, fold))),
    error = function(e) {
      record_failure(method, fold, group, pool_id, if (train_only) 0L else nrow(test),
                     conditionMessage(e), train_only)
    }
  )
  if (train_only) return(NULL)
  dropped <- attr(result, "dropped_test_rows")
  if (!is.null(dropped) && nrow(dropped)) record_dropped(dropped, method, fold, group, pool_id)
  if (is.null(result) || !nrow(result)) return(NULL)
  tryCatch(collect_predictions(
    result,
    list(feature_complete = aligned_test, basic_complete = basic_aligned_test),
    test_meta, method, fold),
           error = function(e) record_failure(method, fold, group, pool_id, nrow(test),
                                              conditionMessage(e), FALSE))
}
