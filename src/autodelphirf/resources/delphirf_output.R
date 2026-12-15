# Outputs of train_delphirf.R: each origin's predictions as soon as its fits finish, the fitting time per
# origin, and the run's final predictions, failure tables and provenance.

# Wall-clock fitting time per retraining origin. A fold may end early with
# `next`, so each fold is closed when the next one starts (and after the loop).
close_fold <- function() {
  if (is.null(open_fold)) return(invisible())
  fold_timings[[length(fold_timings) + 1L]] <<- data.frame(
    fold = if ("fold_id" %in% names(schedule)) schedule$fold_id[[open_fold$fold]] else open_fold$fold,
    cutoff = as.Date(schedule$test_date[[open_fold$fold]]),
    seconds = proc.time()[["elapsed"]] - open_fold$started)
  write_origin_predictions(open_fold$fold, open_fold$first)  # after the timing: not fitting time
  open_fold <<- NULL
}

# See assemble_prediction_parts (prediction_quantiles.R).
assemble_predictions <- function(parts) assemble_prediction_parts(parts, quantile_pools, all_taus)

# Each origin's predictions are written as soon as its fits finish, to
# OUTPUT.by_origin/origin_NNN.csv.gz, so a long backtest can be checked (and its finished
# origins kept) while it runs. The combined OUTPUT is written at the end as before.
write_origin_predictions <- function(fold, first) {
  if (batch_mode || length(out) < first) return(invisible())   # a batch's parts are assembled later
  label <- if ("fold_id" %in% names(schedule)) schedule$fold_id[[fold]] else fold
  dir.create(origin_dir, showWarnings = FALSE, recursive = TRUE)
  part <- file.path(origin_dir, sprintf("origin_%03d.csv.gz", as.integer(label)))
  fwrite(assemble_predictions(out[first:length(out)]), paste0(part, ".tmp"), compress = "gzip")
  file.rename(paste0(part, ".tmp"), part)
  invisible()
}

# The run's outputs once every origin is fitted: the fold timings, the predictions (or, for a batch, its
# raw parts), the fit failures, the unforecast test rows, and the provenance.
write_fit_outputs <- function() {
  fold_timing_table <- if (length(fold_timings)) rbindlist(fold_timings) else
    data.table(fold = integer(), cutoff = as.Date(character()), seconds = numeric())
  fold_timing_path <- paste0(output_path, ".fold_seconds.csv")
  fwrite(fold_timing_table, fold_timing_path)

  if (batch_mode) saveRDS(out, raw_parts_path)   # assembled across batches by models/batched_fit.py
  # A run over the schedule with no predictions at all is a configuration error. One origin (--fold, as a
  # by-origin backtest runs it) can legitimately have nothing to forecast: an empty table is written.
  if (!batch_mode && !length(out) && !unresolved_only && is.na(only_fold)) {
    stop("No comparator predictions were produced -- check the schedule and prepared data.")
  }
  if (!batch_mode) {   # a batch writes no predictions of its own (see --raw-parts)
    result <- if (length(out)) assemble_predictions(out) else empty_prediction_table(experiment_taus)
    # Atomic: in one-origin-at-a-time mode the main output is the same path as the origin file
    # write_origin_predictions has already written; a reader must never see a partial file.
    write_predictions_atomically(result, output_path)
    message("Wrote ", nrow(result), " comparator rows to ", output_path)
  }
  failure_table <- if (length(fit_failures)) rbindlist(fit_failures, fill = TRUE) else
    data.table(method = character(), fold = integer(), group = character(),
               pool_id = character(), expected_test_rows = integer(), error = character(),
               kind = character())
  failure_path <- paste0(output_path, ".fit_failures.csv")
  fwrite(failure_table, failure_path)
  dropped_table <- if (length(dropped_test_rows)) rbindlist(dropped_test_rows, fill = TRUE) else
    data.table(method = character(), fold = integer(), cutoff = as.Date(character()),
               group = character(), pool_id = character(), geo_value = character(),
               reference_date = as.Date(character()), report_date = as.Date(character()),
               lag = numeric(), missing_features = character(), reason = character())
  dropped_path <- paste0(output_path, ".dropped_test_rows.csv")
  fwrite(dropped_table, dropped_path)
  if (nrow(dropped_table)) {
    message("DelphiRF left ", nrow(dropped_table), " test row(s) unforecast because a predictor ",
            "is missing; details: ", dropped_path)
  }
  prediction_failures <- sum(failure_table$kind == "prediction")
  train_only_failures <- sum(failure_table$kind == "train_only")
  if (prediction_failures) {
    warning("DelphiRF completed with ", prediction_failures,
            " failed fit(s); details: ", failure_path, call. = FALSE)
  }
  jsonlite::write_json(list(
    backend = "installed DelphiRF",
    prediction_scale = "working scale; Python export performs the dataset-specific inverse transform",
    package_version = as.character(utils::packageVersion("DelphiRF")),
    package_path = find.package("DelphiRF"),
    methods = requested_methods,
    genuine_training = genuine_training,
    genuine_testing = genuine_testing,
    model_backend = model_backend,
    model_save_dir = if (keep_models) model_save_dir else NA_character_,
    models_saved = keep_models,
    model_mode = model_mode,
    fit_status = if (prediction_failures) "partial_failure" else "complete",
    fit_failure_count = prediction_failures,
    train_only_failure_count = train_only_failures,
    fit_failures_file = failure_path,
    fit_failures = as.data.frame(failure_table),
    dropped_test_row_count = nrow(dropped_table),
    dropped_test_rows_by_reason = as.list(table(dropped_table$reason)),
    dropped_test_rows_file = dropped_path,
    fitting_seconds_total = sum(fold_timing_table$seconds),
    fold_seconds_file = fold_timing_path,
    weekday_groups = weekday_groups,
    calendar_indicators_constant_in_triangle = I(constant_calendar_in_triangle),
    effective_base_params = effective_base_params,
    taus = experiment_taus,
    revision_offset = revision_offset,
    naive_extras_penalty = naive_extras_penalty,
    revroute_extras_penalty = revroute_extras_penalty
  ), paste0(output_path, ".provenance.json"), auto_unbox = TRUE, pretty = TRUE)
}
