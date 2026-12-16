# CLI flags of train_delphirf.R and the shared DelphiRF fitting settings.
#
# The defaults and allowed values of the fitting settings (revision offset, extras penalties, model
# backend, LP solver, lambda, gamma, quantiles) come from fitting_settings.json, the same file the
# Python pipeline reads, so neither side keeps its own copy.

parse_flags <- function(flag_args) {
  flags <- list()
  i <- 1L
  while (i <= length(flag_args)) {
    key <- flag_args[[i]]
    if (!startsWith(key, "--")) stop("Expected a --flag, got: ", key)
    name <- sub("^--", "", key)
    if (i == length(flag_args)) stop("Flag --", name, " is missing a value")
    flags[[name]] <- flag_args[[i + 1L]]
    i <- i + 2L
  }
  flags
}
get_flag <- function(name, default) if (is.null(flags[[name]])) default else flags[[name]]
get_bool_flag <- function(name, default) {
  value <- tolower(as.character(get_flag(name, if (default) "true" else "false")))
  if (!value %in% c("true", "false")) {
    stop("--", name, " must be true or false")
  }
  identical(value, "true")
}

# The shared fitting settings (fitting_settings.json beside this script).
load_fitting_settings <- function(resource_dir) {
  jsonlite::fromJSON(file.path(resource_dir, "fitting_settings.json"), simplifyVector = FALSE)
}

# A choice flag: its default and allowed values from fitting_settings.json.
get_choice_flag <- function(setting) {
  match.arg(get_flag(setting$flag, setting$default), unlist(setting$choices))
}

# The quantiles of a fit (--taus; the pipeline always passes the shared levels).
read_taus_flag <- function() {
  taus <- sort(as.numeric(strsplit(get_flag("taus", "0.5"), "[,;[:space:]]+")[[1]]))
  if (!length(taus) || any(!is.finite(taus)) || any(taus <= 0 | taus >= 1) || anyDuplicated(taus)) {
    stop("--taus must contain unique quantiles strictly between 0 and 1.")
  }
  if (!any(abs(taus - 0.5) < 1e-10)) {
    stop("--taus must include 0.5 (comparators are reported at the median).")
  }
  taus
}
