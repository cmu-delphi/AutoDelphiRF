# Per-case ordering of quantile predictions, shared by the DelphiRF training adapter.

# Sort each row's quantiles (columns in increasing tau) so they do not cross.
# A row missing some quantiles (a failed fit) has the quantiles it does have
# sorted among the same columns; only the missing ones stay NA. A complete row
# is sorted exactly as before.
sort_case_quantiles <- function(m) {
  m <- as.matrix(m)
  complete <- stats::complete.cases(m)
  if (any(complete)) m[complete, ] <- t(apply(m[complete, , drop = FALSE], 1L, sort))
  partial <- which(!complete & rowSums(!is.na(m)) > 1L)
  for (i in partial) {
    present <- !is.na(m[i, ])
    m[i, present] <- sort(m[i, present])
  }
  m
}

# Rows of one or more origins as written: with per-quantile pools, one row per case whose
# quantiles come from each quantile's pool, sorted per case. Rows are grouped within an origin
# (the keys include fold), so the origins' files together hold the same rows as the full file.
assemble_prediction_parts <- function(parts, quantile_pools, taus) {
  result <- rbindlist(parts, fill = TRUE)
  if (quantile_pools) {
    # One row per case: each quantile comes from that quantile's pool. Then
    # sort the quantiles per case (DelphiRF's within-fit sorting is off).
    keys <- c("method", "fold", "cutoff", "geo_value", "reference_date", "report_date", "lag",
              "target_date")
    first_value <- function(x) { x <- x[!is.na(x)]; if (length(x)) x[[1L]] else NA_real_ }
    result <- result[, lapply(.SD, first_value), by = keys]
    qn <- paste0("q", vapply(taus, format, "", trim = TRUE, scientific = FALSE))
    for (cols in list(qn, paste0(qn, "_working"))) {
      cols <- intersect(cols, names(result))
      if (!length(cols)) next
      m <- sort_case_quantiles(result[, ..cols])
      result[, (cols) := as.data.table(m)]
    }
    result[, prediction := q0.5]
    if ("q0.5_working" %in% names(result)) result[, prediction_working := q0.5_working]
  }
  result
}

# The prediction table of a run that forecast nothing.
empty_prediction_table <- function(taus) {
  result <- data.table(
    method = character(), fold = integer(), cutoff = as.Date(character()),
    geo_value = character(), reference_date = as.Date(character()),
    report_date = as.Date(character()), lag = integer(),
    target_date = as.Date(character()), prediction = numeric())
  for (tau in taus) {
    result[[paste0("q", format(tau, trim = TRUE, scientific = FALSE))]] <- numeric()
  }
  result
}

# Written to a temporary file and renamed, so a reader never sees a partial file.
write_predictions_atomically <- function(result, path) {
  tmp <- paste0(path, ".tmp")
  if (grepl("\\.gz$", path)) fwrite(result, tmp, compress = "gzip") else fwrite(result, tmp)
  if (!file.rename(tmp, path)) stop("could not move ", tmp, " to ", path)
  invisible(path)
}
