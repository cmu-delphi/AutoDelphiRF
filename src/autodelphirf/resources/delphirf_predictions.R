# Prediction assembly helpers: map DelphiRF's returned rows back to the test cases with every quantile,
# and keep a quantile-specific pool's own quantiles. Combining the parts and sorting each case's
# quantiles is assemble_prediction_parts() (prediction_quantiles.R).

# Map DelphiRF's returned rows back to the test cases and keep every quantile.
collect_predictions <- function(result, alignment_candidates, test_meta, method, fold) {
  # Include geo_value in the join key whenever the prediction frame carries it.
  # A per-location fit has one location so the date/lag triple is unique, but a
  # pooled fit spans every location and the triple repeats once per location --
  # joining on it alone fans each predicted row out across all of them.
  # revision_forecast keeps only basic_cols + covariates + response, so
  # geo_value is dropped. A per-location fit does not care -- its date/lag
  # triple is unique -- but a pooled fit spans every location and the triple
  # repeats once per location, so joining on it alone fans each predicted row
  # out across all of them. The returned frame is the test frame with
  # prediction columns appended, in the order of the filtered test frame.
  if (!("geo_value" %in% names(result))) {
    key_columns <- c("reference_date", "report_date", "lag")
    same_ordered_keys <- function(candidate) {
      if (nrow(result) != nrow(candidate)) return(FALSE)
      result_keys <- lapply(as.data.frame(result)[, key_columns, drop = FALSE], as.character)
      candidate_keys <- lapply(as.data.frame(candidate)[, key_columns, drop = FALSE], as.character)
      identical(result_keys, candidate_keys)
    }
    valid_candidates <- alignment_candidates[
      vapply(alignment_candidates, same_ordered_keys, logical(1))]
    if (length(valid_candidates) == 0L) {
      expected <- paste(vapply(alignment_candidates, nrow, integer(1)), collapse = " or ")
      stop("cannot align predictions to DelphiRF's complete test rows: returned ",
           nrow(result), " rows for ", expected,
           " valid test rows, or the ordered date/lag keys differ")
    }
    # Ordinary fits use feature_complete. Constant-response fits do not need
    # predictors and therefore use DelphiRF's basic-key completeness path.
    matched_test <- valid_candidates[[1L]]
    result$geo_value <- as.character(matched_test$geo_value)
  } else {
    result$geo_value <- as.character(result$geo_value)
  }
  result <- merge(result, test_meta, by = c("reference_date", "report_date", "lag", "geo_value"),
                  all.x = TRUE, sort = FALSE)
  if (anyDuplicated(result[, c("geo_value", "reference_date", "report_date", "lag")])) {
    stop("duplicated prediction rows after the test-metadata join for ", method)
  }
  out <- data.frame(
    method = method,
    fold = if ("fold_id" %in% names(schedule)) schedule$fold_id[[fold]] else fold,
    cutoff = as.Date(schedule$test_date[[fold]]),
    geo_value = as.character(result$geo_value), reference_date = result$reference_date,
    report_date = result$report_date, lag = result$lag, target_date = result$target_date,
    prediction = result$predicted_tau0.5,
    prediction_working = result$predicted_tau0.5_working,
    # The row's working scale a: predictions are a * expm1(working), clamped.
    log1p_scale = result$log1p_scale,
    stringsAsFactors = FALSE
  )
  # Carry EVERY fitted quantile, not only the median. `prediction` stays the
  # median so the existing point-comparator contract is unchanged, and each
  # requested tau is added as its own `q<tau>` column. Without this the other
  # eight quantile regressions are fitted at full cost and then discarded, so
  # an imported comparator could never be scored on WIS or coverage.
  for (tau in experiment_taus) {
    source_col <- paste0("predicted_tau", format(tau, trim = TRUE, scientific = FALSE))
    if (!source_col %in% names(result)) {
      stop("DelphiRF returned no column '", source_col, "'; requested taus and ",
           "returned quantile columns disagree.")
    }
    out[[paste0("q", format(tau, trim = TRUE, scientific = FALSE))]] <- result[[source_col]]
    working_col <- paste0(source_col, "_working")
    if (!working_col %in% names(result)) {
      stop("DelphiRF returned no column '", working_col, "'; reporting- and ",
           "working-scale predictions must be emitted together.")
    }
    out[[paste0("q", format(tau, trim = TRUE, scientific = FALSE), "_working")]] <-
      result[[working_col]]
  }
  out
}

# Quantile-specific pools: keep only the quantiles this pool serves (a pool
# that does not serve the median leaves `prediction` empty; it is rebuilt from
# q0.5 after all pools are combined).
keep_tau <- function(z, taus) {
  z <- as.data.table(z)
  qcols <- grep("^q[0-9.]+(_working)?$", names(z), value = TRUE)
  keep <- paste0("q", vapply(taus, format, "", trim = TRUE, scientific = FALSE))
  drop <- setdiff(qcols, c(keep, paste0(keep, "_working")))
  if (length(drop)) z[, (drop) := NULL]
  if (!any(abs(taus - 0.5) < 1e-9)) z[, c("prediction", "prediction_working") := NA_real_]
  z
}
