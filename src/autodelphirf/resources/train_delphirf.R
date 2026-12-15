#!/usr/bin/env Rscript
#
# Fit the requested AutoDelphiRF model choices through the installed DelphiRF
# package and write one prediction row for every scheduled case and method.
#
# Usage:
#   Rscript train_delphirf.R PREPARED_DIR RAW_CSV \
#       SCHEDULE_CSV OUTPUT_CSV [--flags...]
#
# PREPARED_DIR contains the prepared files created by prepare_triangle.R.
# RAW_CSV is the original revision archive (kept for the call's shape; not read).
# SCHEDULE_CSV contains the rolling training and testing dates.
# OUTPUT_CSV receives the long prediction table.
#
# The entry point only reads the flags and runs the steps; each step lives in a helper file:
#   delphirf_settings.R    CLI flags and the shared fitting settings (fitting_settings.json)
#   delphirf_fit_policy.R  the method-fitting policy shared by single and multi fits
#   delphirf_data.R        prepared triangles, calendar screen, model parameters, origin windows
#   delphirf_single_fit.R  one revision_forecast() fit, with failures recorded
#   delphirf_revroute.R    RevRoute DelphiRF: per-quantile pools (multi-fit, batched) or one partition
#   delphirf_comparators.R Global and Naive DelphiRF
#   delphirf_predictions.R mapping DelphiRF's rows back to the cases
#   delphirf_output.R      per-origin and final outputs, provenance
#   prediction_quantiles.R assembling the prediction parts (shared with assemble_delphirf_parts.R)

suppressPackageStartupMessages({
  library(data.table)
  library(jsonlite)
  library(DelphiRF)
})

script_argument <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", script_argument[grepl("^--file=", script_argument)][1])
resource_dir <- dirname(normalizePath(script_path))
for (helper in c("prediction_quantiles.R", "delphirf_settings.R", "delphirf_fit_policy.R",
                 "delphirf_data.R", "delphirf_single_fit.R", "delphirf_predictions.R",
                 "delphirf_revroute.R", "delphirf_comparators.R", "delphirf_output.R")) {
  source(file.path(resource_dir, helper), local = TRUE)
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop("usage: train_delphirf.R PREPARED_DIR RAW_CSV SCHEDULE_CSV ",
       "OUTPUT_CSV [--flags...]")
}
positional <- args[1:4]
flag_args <- if (length(args) > 4L) args[5:length(args)] else character(0)
flags <- parse_flags(flag_args)
fitting_settings <- load_fitting_settings(resource_dir)

prepared_dir <- normalizePath(positional[[1]])
raw_path     <- normalizePath(positional[[2]])
schedule_path <- normalizePath(positional[[3]])
output_path  <- positional[[4]]
dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)

# Training deliberately uses the installed DelphiRF package. RevRoute must not
# silently substitute its own quantile-regression implementation or a source
# checkout whose uncommitted state is absent from the run manifest.

# DelphiRF already knows how to save and reload fitted models. AutoDelphiRF
# supplies a persistent directory so a retrospective run also becomes the
# reusable model history for later releases of the same archive.
model_save_dir <- normalizePath(
  get_flag("model-save-dir", tempfile("delphirf_models_")), mustWork = FALSE)
dir.create(model_save_dir, recursive = TRUE, showWarnings = FALSE)
model_mode <- match.arg(get_flag("model-mode", "train"), c("train", "auto"))
# Saved models let a later update reuse this run's fits (the default). With --save-models false no model
# is kept: forecasts are the same, and fits that would only save a model for later are skipped.
keep_models <- tolower(get_flag("save-models", "true")) %in% c("true", "1", "yes")
if (!keep_models && !identical(model_mode, "train"))
  stop("--save-models false needs --model-mode train: reusing models needs saved models")

ref_col    <- get_flag("ref-col", "reference_date")
report_col <- get_flag("report-col", "report_date")
geo_col    <- get_flag("geo-col", "geo_value")
constant_geo <- get_flag("constant-geo", "")
value_col  <- get_flag("value-col", "value")
# Selects the value columns at preparation (as DelphiRF's data_preprocessing() does);
# here a label in model cache folder names. Bounds follow the triangle's upper_bound column.
value_type <- match.arg(get_flag("value-type", "count"), c("count", "fraction"))
genuine_training <- get_bool_flag("genuine-training", TRUE)
genuine_testing <- get_bool_flag("genuine-testing", TRUE)
# Optional denominator column: set when the triangle was built from numerator and
# denominator columns. A one-value-column dataset (a count, or a rate or
# percentage such as nssp_*) has no denominator.
denom_col <- get_flag("denom-col", "")
# Working scale z = log1p(x / a), DelphiRF's log1p_scale a. --log1p-scale empty (the
# default) is adaptive: for each location, the median positive genuine release
# reported by the fold's cutoff, reset at every cutoff so later releases never
# enter it. A positive number fixes a for every location and fold.
log1p_scale_flag <- get_flag("log1p-scale", "")
fixed_log1p_scale <- if (nzchar(log1p_scale_flag)) suppressWarnings(as.numeric(log1p_scale_flag)) else NULL
if (!is.null(fixed_log1p_scale) && (!is.finite(fixed_log1p_scale) || fixed_log1p_scale <= 0)) {
  stop("--log1p-scale must be a positive number, or empty for the adaptive scale")
}
lag_terms  <- as.integer(strsplit(get_flag("lag-terms", "7,14"), ",")[[1]])
weekday_groups <- jsonlite::fromJSON(get_flag("weekdays-json", "{}"), simplifyVector = FALSE)
if (is.null(weekday_groups)) weekday_groups <- list()
requested_methods <- trimws(strsplit(
  get_flag("methods", "RevRoute DelphiRF"), ","
)[[1]])
check_requested_methods(requested_methods)
revision_args <- check_delphirf_api()

# The fitting settings (defaults and allowed values: fitting_settings.json). The revision offset and the
# extras penalties are independent: --revision-offset true fits the remaining revision Z* - Z_l with the
# provisional value Z_l as a fixed offset (DelphiRF's revision_offset), false fits the target directly;
# it is always passed to DelphiRF, so the result never depends on DelphiRF's own default.
model_backend <- get_choice_flag(fitting_settings$model_backend)
revision_offset <- get_bool_flag(fitting_settings$revision_offset$flag,
                                 isTRUE(fitting_settings$revision_offset$default))
naive_extras_penalty <- get_choice_flag(fitting_settings$naive_extras_penalty)
revroute_extras_penalty <- get_choice_flag(fitting_settings$revroute_extras_penalty)
extras_support <- check_extras_support(revision_args)
lp_solver <- get_flag(fitting_settings$lp_solver$flag, fitting_settings$lp_solver$default)
experiment_taus <- read_taus_flag()
only_fold <- suppressWarnings(as.integer(get_flag("fold", NA_character_)))
# The origin whose train-only pool fits are kept (later updates reuse them). Default: the last
# origin run here. A backtest run one origin at a time passes the schedule's last origin.
latest_fold <- suppressWarnings(as.integer(get_flag("latest-fold", NA_character_)))
# Folder for the per-origin prediction files (default OUTPUT.by_origin).
origin_dir_flag <- get_flag("origin-dir", NA_character_)
origin_dir <- if (is.na(origin_dir_flag)) paste0(output_path, ".by_origin") else origin_dir_flag
# Batched fitting (county mode; models/batched_fit.py fits one origin's pools in batches, each R process
# loading only its tasks' rows). Without these flags one process fits everything, as always.
#   --batch-specs: the (tau, pool) fits of this batch; other fits are skipped.
#   --fallback-ok: fits whose tasks' lags were loaded, so they may widen to every row at those lags.
#   --batch-complete: this batch loaded every task, so a fit may widen to all rows.
#   --constant-calendar: calendar indicators constant over the whole triangle (computed by the planner).
#   --raw-parts: save the raw fit outputs here instead of writing predictions (assembled across batches).
#   --scale-releases: every location's genuine releases (geo_value, value_raw) reported by the origin's
#     cutoff, from the whole triangle; the adaptive scale is measured from them, as a batch (or a
#     chunked backtest's slice) holds only part of each location's history.
pair_keys <- function(frame) paste(vapply(frame$tau, format, "", scientific = FALSE, trim = TRUE), frame$pool)
batch_specs_path <- get_flag("batch-specs", "")
batch_mode <- nzchar(batch_specs_path)
batch_pairs <- if (batch_mode) pair_keys(fread(batch_specs_path)) else character(0)
fallback_ok_path <- get_flag("fallback-ok", "")
fallback_ok_pairs <- if (nzchar(fallback_ok_path)) pair_keys(fread(fallback_ok_path)) else character(0)
batch_complete <- get_bool_flag("batch-complete", FALSE)
constant_calendar_path <- get_flag("constant-calendar", "")
raw_parts_path <- get_flag("raw-parts", "")
scale_releases_path <- get_flag("scale-releases", "")
pool_assignments_path <- get_flag("revroute-pools", "")
pool_assignments <- if (nzchar(pool_assignments_path)) read_with_text_geo(pool_assignments_path) else NULL
# Quantile-specific pools (BV-Pinball-Q): the pool file has a `tau` column and a
# separate partition per quantile level. Each distinct pool is fitted once with
# the quantiles that use it; each case takes q<tau> from its tau's pool.
all_taus <- experiment_taus
quantile_pools <- !is.null(pool_assignments) && "tau" %in% names(pool_assignments)
pool_taus <- if (quantile_pools) sort(unique(pool_assignments$tau)) else NA_real_
if (quantile_pools) {
  missing_taus <- setdiff(round(all_taus, 9), round(pool_taus, 9))
  if (length(missing_taus)) {
    stop("quantile-specific pools lack quantile level(s) ", paste(missing_taus, collapse = ", "))
  }
  # A fit no longer holds all quantiles, so DelphiRF's within-fit sorting would
  # sort each quantile only against those sharing its pool. Switch it off; all
  # quantiles are sorted once per case after they are combined.
  utils::assignInNamespace("rearrange_quantile_predictions", function(predictions) predictions,
                           "DelphiRF")
}
# Processes for the per-quantile pool fits of one origin (1 = in turn).
fit_cores <- suppressWarnings(as.integer(get_flag("fit-cores", "1")))
if (is.na(fit_cores) || fit_cores < 1L) stop("--fit-cores must be a positive integer")
issued_forecasts_path <- get_flag("issued-forecasts", "")
issued_forecasts <- if (nzchar(issued_forecasts_path) && file.exists(issued_forecasts_path)) {
  read_with_text_geo(issued_forecasts_path)
} else NULL
unresolved_only <- identical(tolower(get_flag("unresolved-only", "false")), "true")

schedule <- fread(schedule_path)
schedule[, test_date := as.Date(test_date)]
if (!nrow(schedule)) stop("Schedule is empty: ", schedule_path)
# Fold k is the k-th origin in calendar order, exactly as Python numbers it.
setorder(schedule, test_date)
if (!is.na(only_fold) && (only_fold < 1L || only_fold > nrow(schedule))) {
  stop("--fold ", only_fold, " is outside the schedule's ", nrow(schedule), " origins")
}
temporal_resol <- tolower(as.character(schedule$temporal_resolution[[1]]))
test_lags <- naive_test_lags(schedule, temporal_resol)

all_data <- check_scaled_triangle(load_prepared_triangles(prepared_dir))
all_data <- add_weekday_groups(all_data, weekday_groups)
constant_calendar_in_triangle <- constant_calendar_indicators(constant_calendar_path)
if (length(constant_calendar_in_triangle)) {
  message("Calendar indicators constant in the prepared triangle, excluded: ",
          paste(constant_calendar_in_triangle, collapse = ", "))
}
effective_base_params <- model_params(all_data)
target_column <- as.character(schedule$target_column[[1]])
# DelphiRF's `smoothed_target` picks the response column: TRUE ->
# log_value_target_7dav, FALSE -> log_value_target. Deriving it from the
# schedule's own target_column guarantees the comparator predicts exactly the
# column the RevRoute run is evaluated against, instead of being hardcoded to
# the smoothed one. That distinction is real: the chng FRACTION build predicts
# the smoothed target and the chng COUNT build the unsmoothed one, matching
# DelphiRF's chng_fraction_config.R / chng_count_config.R.
smoothed_target <- grepl("_7dav$", target_column)
smoothed_flag <- get_flag("smoothed-target", NA_character_)
if (!is.na(smoothed_flag)) smoothed_target <- toupper(smoothed_flag) %in% c("TRUE","T","YES","1")
message("smoothed_target = ", smoothed_target, " (from target_column '", target_column, "')")
# The offset column DelphiRF uses with --revision-offset (its revision_offset_column()).
offset_column <- if (revision_offset) {
  if (smoothed_target) "log_value_7dav" else "log_value_raw"
} else NULL
if (revision_offset) message("revision_offset = TRUE (offset column ", offset_column, ")")
if (!(target_column %in% names(all_data))) {
  stop("Schedule's target_column '", target_column, "' is not in the prepared data.")
}
target_as_of <- check_prepared_targets(all_data, schedule)

fit_failures <- list()
dropped_test_rows <- list()
out <- list()
fold_ids <- if (is.na(only_fold)) seq_len(nrow(schedule)) else only_fold
fold_timings <- list()
open_fold <- NULL

for (fold in fold_ids) {
  close_fold()
  open_fold <- list(fold = fold, started = proc.time()[["elapsed"]], first = length(out) + 1L)
  window <- origin_window(fold)
  # Every location's log features on its scale at this cutoff (see scale_at_cutoff()).
  fold_data <- scale_at_cutoff(all_data, window$cutoff)
  anchors <- origin_anchors(window$cutoff, fold_data)
  training <- origin_training(fold, window$cutoff, window$next_cutoff, fold_data)
  testing <- origin_testing(fold, window$cutoff, window$next_cutoff, fold_data)
  # A by-origin run starts one R process for one fold. Once its anchors and two working subsets
  # exist, the complete triangle is dead weight during fitting; provenance uses the cached params.
  if (length(fold_ids) == 1L) rm(all_data)
  rm(fold_data)
  invisible(gc(FALSE))
  if (!nrow(training)) next
  # RevRoute persists every pool at its scheduled origin even when no report
  # is released that day.  An empty test set therefore means train-only for
  # RevRoute, while comparator methods with no test cases have nothing to do.
  if (!nrow(testing) && !("RevRoute DelphiRF" %in% requested_methods)) next

  if ("RevRoute DelphiRF" %in% requested_methods && quantile_pools) {
    fit_revroute_quantile_pools(fold)
  } else if ("RevRoute DelphiRF" %in% requested_methods) {
    fit_revroute_partition(fold)
  }
  if ("Global DelphiRF" %in% requested_methods) fit_global(fold)
  if ("Naive DelphiRF" %in% requested_methods) fit_naive(fold)
  message("DelphiRF comparators: fold ", fold, "/", nrow(schedule), " complete")
}
close_fold()
write_fit_outputs()
