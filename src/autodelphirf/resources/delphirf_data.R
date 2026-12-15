# Prepared data for train_delphirf.R: reading the prepared triangles, the fitting weekday groups, the
# calendar-indicator screen, each fit's model parameters, the target checks, and each origin's
# anchors, training rows and test rows.

# A location is a label, never a number: "01" and "1" are different locations.
read_with_text_geo <- function(path, column = "geo_value") {
  # fread needs R.utils for gzipped files; base R reads them without it.
  if (grepl("\\.gz$", path) && !requireNamespace("R.utils", quietly = TRUE)) {
    header <- names(utils::read.csv(gzfile(path), nrows = 1L, check.names = FALSE))
    classes <- if (column %in% header) setNames("character", column) else NA
    return(as.data.table(utils::read.csv(gzfile(path), colClasses = classes,
                                         check.names = FALSE, stringsAsFactors = FALSE)))
  }
  header <- names(fread(path, nrows = 0L))
  if (column %in% header) fread(path, colClasses = setNames(list(column), "character"))
  else fread(path)
}

# One format only, chosen exactly as Python's core.io.triangle_files does: the
# first suffix in the order .parquet, .csv.gz, .csv that matches any triangle
# wins outright, so a stale export in another format cannot load a location twice.
load_prepared_triangles <- function(prepared_dir) {
  non_triangle_stems <- c("inventory", "test_dates", "genuine_rows", "raw_source",
                          "skipped_locations", "cleaned_releases")
  location_files <- character(0)
  for (suffix in c(".parquet", ".csv.gz", ".csv")) {
    candidates <- list.files(prepared_dir, full.names = TRUE)
    candidates <- candidates[endsWith(basename(candidates), suffix)]
    stems <- substr(basename(candidates), 1L, nchar(basename(candidates)) - nchar(suffix))
    candidates <- candidates[!stems %in% non_triangle_stems]
    if (length(candidates)) {
      location_files <- candidates
      break
    }
  }
  if (!length(location_files)) stop("No prepared triangles found in ", prepared_dir)
  all_data <- rbindlist(lapply(location_files, function(path) {
    d <- if (grepl("\\.parquet$", path)) {
      if (!requireNamespace("arrow", quietly = TRUE)) stop("Reading Parquet needs R package 'arrow'.")
      as.data.frame(arrow::read_parquet(path))
    } else as.data.frame(read_with_text_geo(path))
    d$reference_date <- as.Date(d$reference_date)
    d$report_date <- as.Date(d$report_date)
    d$target_date <- as.Date(d$target_date)
    if (!("geo_value" %in% names(d))) d$geo_value <- tools::file_path_sans_ext(basename(path))
    d
  }), fill = TRUE)
  setDT(all_data)
  setorder(all_data, geo_value, report_date, reference_date)
  all_data
}

# DelphiRF keeps a canonical indicator for every weekday in the prepared
# triangle. AutoDelphiRF's pre-diagnosis chooses the contrasts used for
# fitting. Days not represented by a group form the reference category.
canonical_weekdays <- c("Mon", "Tue", "Wed", "Thurs", "Fri", "Sat", "Sun")
add_weekday_groups <- function(frame, groups) {
  if (!length(groups)) return(frame)
  # Every group is computed from the canonical columns before any is written,
  # so a group labelled with a weekday name cannot overwrite a column that a
  # later group still reads. The same groups define the reference-date (_ref)
  # and report-date (_issue) weekday features.
  indicators <- list()
  for (group_name in names(groups)) {
    members <- as.character(groups[[group_name]])
    for (axis in c("ref", "issue")) {
      sources <- paste0(members, "_", axis)
      missing <- setdiff(sources, names(frame))
      if (length(missing)) {
        stop("prepared triangle is missing canonical weekday column(s): ",
             paste(missing, collapse = ", "))
      }
      indicators[[paste0(group_name, "_", axis)]] <- as.integer(
        rowSums(as.data.frame(frame)[, sources, drop = FALSE], na.rm = FALSE) > 0)
    }
  }
  for (column in names(indicators)) frame[[column]] <- indicators[[column]]
  frame
}

# Calendar indicators (weekday groups on the reference and report dates, and
# week of month) that never vary carry no information. Screened twice: on the
# prepared triangle's genuine observations, and again within each training
# sample, where a further indicator can be constant.
is_calendar_indicator <- function(columns) grepl("_(ref|issue)$", columns)
constant_columns <- function(frame, columns) {
  columns[vapply(columns, function(column) {
    if (!(column %in% names(frame))) return(FALSE)
    values <- frame[[column]]
    values <- values[!is.na(values)]
    length(unique(values)) < 2L
  }, logical(1))]
}
calendar_candidates <- function() {
  base <- DelphiRF:::create_params_list(all_data[0], lag_terms, temporal_resol)
  grouped <- if (temporal_resol == "daily" && length(weekday_groups)) {
    c(paste0(names(weekday_groups), "_ref"), paste0(names(weekday_groups), "_issue"))
  } else character(0)
  unique(c(base, grouped))[is_calendar_indicator(unique(c(base, grouped)))]
}
# The calendar indicators constant in the prepared triangle's genuine rows (a batch reads the planner's
# screen of the whole triangle from --constant-calendar).
constant_calendar_indicators <- function(constant_calendar_path) {
  if (nzchar(constant_calendar_path)) {
    # A batch holds part of the triangle: the planner screened the whole triangle's genuine rows.
    return(intersect(calendar_candidates(), readLines(constant_calendar_path)))
  }
  genuine_rows <- all_data[genuine_event == TRUE]
  constant_columns(genuine_rows, calendar_candidates())
}

model_params <- function(train) {
  base <- DelphiRF:::create_params_list(train, lag_terms, temporal_resol)
  canonical <- c(paste0(canonical_weekdays, "_ref"),
                 paste0(canonical_weekdays, "_issue"))
  base <- setdiff(base, canonical)
  grouped <- if (temporal_resol == "daily" && length(weekday_groups)) {
    c(paste0(names(weekday_groups), "_ref"),
      paste0(names(weekday_groups), "_issue"))
  } else character(0)
  params <- unique(c(base, grouped))
  calendar <- params[is_calendar_indicator(params)]
  excluded <- union(constant_calendar_in_triangle,
                    constant_columns(train, calendar))
  setdiff(params, excluded)
}

# The prepared triangle is the one definition of each target's date:
# prepare_triangle.R writes target_date = reference_date + L, and it is used
# here as stored. A triangle that disagrees was built by an older version.
# Returns the as-of date recorded at preparation.
check_prepared_targets <- function(all_data, schedule) {
  rebuild <- paste0("Rebuild it with the current version: `autodelphirf prepare` ",
                    "(or `autodelphirf run --archive ...`).")
  if (!("target_as_of_date" %in% names(schedule)) || all(is.na(schedule$target_as_of_date))) {
    stop("the prepared schedule records no target_as_of_date. ", rebuild, call. = FALSE)
  }
  target_as_of <- max(as.Date(schedule$target_as_of_date), na.rm = TRUE)
  mismatched <- sum(all_data$target_date != all_data$reference_date +
                      as.integer(schedule$target_lag[[1]]), na.rm = TRUE) +
    sum(is.na(all_data$target_date))
  if (mismatched) {
    stop(mismatched, " prepared row(s) have a target_date other than reference_date + ",
         schedule$target_lag[[1]], " days; the prepared dataset is incompatible. ", rebuild,
         call. = FALSE)
  }
  # Before the recorded as-of date reaches t + L the forward-filled value is
  # still provisional, so it is not a target (prepare_triangle.R already
  # withholds it; this keeps training independent of how the file was written).
  target_value_columns <- grep("^(log_)?value_target", names(all_data), value = TRUE)
  for (column in target_value_columns) {
    set(all_data, which(all_data$target_date > target_as_of), column, NA)
  }
  target_as_of
}

# The test window of origin `fold`: its cutoff and the next origin's (or the window's end).
origin_window <- function(fold) {
  cutoff <- schedule$test_date[[fold]]
  next_cutoff <- if ("testing_days" %in% names(schedule) &&
                     is.finite(schedule$testing_days[[fold]])) {
    cutoff + as.integer(schedule$testing_days[[fold]])
  } else if (fold < nrow(schedule)) schedule$test_date[[fold + 1L]] else
    as.Date(schedule$experiment_end_date[[fold]])
  list(cutoff = cutoff, next_cutoff = next_cutoff)
}

# The triangle must be on DelphiRF's working scale log1p(x / a), with each row's a
# in its log1p_scale column; an older triangle (log(x + 1)) has none.
check_scaled_triangle <- function(frame) {
  if (!all(c("log1p_scale", "value_raw") %in% names(frame))) {
    stop("The prepared triangle has no log1p_scale column: it was built by an older DelphiRF, ",
         "on the log(x + 1) scale. Prepare the dataset again with the current DelphiRF.")
  }
  invisible(frame)
}

# The triangle at a fold's cutoff: every location's log features re-expressed on
# its working scale at that cutoff (see --log1p-scale), before the observation
# weights are measured from them. Each row carries its scale in log1p_scale, which
# DelphiRF uses to return that row's predictions to the reporting scale, so
# locations on different scales can share one pooled fit.
scale_at_cutoff <- function(frame, cutoff) {
  shift <- if (!is.null(fixed_log1p_scale)) {
    rep(fixed_log1p_scale, nrow(frame))
  } else {
    released <- if (nzchar(scale_releases_path)) {
      as.data.table(read_with_text_geo(scale_releases_path))
    } else frame[report_date <= cutoff & genuine_event == TRUE]
    scales <- released[, .(scale = DelphiRF::adaptive_log1p_scale(value_raw)), by = geo_value]
    scale <- scales$scale[match(frame$geo_value, scales$geo_value)]
    scale[is.na(scale)] <- 1
    scale
  }
  # Always recomputed from the value columns, even when the scale is unchanged:
  # the triangle's own log columns went through a CSV round trip (15 digits), so
  # reusing them would make the same origin's fit depend on the triangle it came from.
  setDT(DelphiRF::add_log_transformed(as.data.frame(frame), log1p_scale = shift))
}

# The forecast context of an origin: for every location and lag, the
# latest row reported on or before the cutoff, whether or not its target has
# matured or it is a genuine release. Training weights are measured from it.
origin_anchors <- function(cutoff, frame) {
  anchor_columns <- c("geo_value", "report_date", "lag", "log_value_7dav",
                      "log_value_7dav_lag7")
  anchor_source <- frame[report_date <= cutoff, ..anchor_columns]
  anchors <- DelphiRF::create_weight_anchors(anchor_source, cutoff, by = "geo_value")
  rm(anchor_source)
  anchors
}

# The training rows of origin `fold`.
origin_training <- function(fold, cutoff, next_cutoff, frame) {
  training <- frame[
    # The update ingests the current day's release before fitting. Targets
    # observable on the origin date are therefore valid training outcomes;
    # report-state feature rows released on the origin are also observable.
    report_date < next_cutoff & report_date <= cutoff & target_date <= cutoff &
      target_date > cutoff - schedule$training_days[[fold]] &
      !is.na(get(target_column)) & is.finite(value_7dav)
  ]
  if (genuine_training) training <- training[genuine_event == TRUE]
  training
}

# The test rows of origin `fold` (an update keeps only unresolved, not yet issued cases).
origin_testing <- function(fold, cutoff, next_cutoff, frame) {
  # A reference date whose trailing 7-day window is still incomplete has no
  # 7-day-average features (DelphiRF leaves them missing), so it can neither
  # train nor be forecast; build_cases drops the same rows.
  testing <- frame[report_date >= cutoff & report_date < next_cutoff &
                        is.finite(value_7dav)]
  if (genuine_testing) testing <- testing[genuine_event == TRUE]
  if (unresolved_only) {
    # Unresolved: the stored target date is after the as-of date recorded at
    # preparation (not the latest report seen, which can be earlier than it).
    testing <- testing[target_date > target_as_of]
    if (nrow(testing)) testing[, (target_column) := NA_real_]
  }
  if (!is.null(issued_forecasts) && nrow(testing)) {
    issued <- copy(issued_forecasts)
    issued[, cutoff := as.Date(cutoff)]
    issued <- issued[cutoff == as.Date(schedule$test_date[[fold]])]
    if (nrow(issued)) {
      issued[, reference_date := as.Date(reference_date)]
      issued[, report_date := as.Date(report_date)]
      issued[, lag := as.integer(lag)]
      issued[, geo_value := as.character(geo_value)]
      testing <- testing[!issued, on = .(geo_value, reference_date, report_date, lag)]
    }
  }
  testing
}
