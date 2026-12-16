# The method-fitting policy: what the installed DelphiRF must offer, which extras penalty each method
# uses, and the one set of DelphiRF arguments every fit gets. Single fits (revision_forecast()) and the
# per-origin multi-fit of RevRoute's pools (revision_forecast_multi(), also used by batched county-mode
# fits) both take their arguments from fit_policy_args(), so the two cannot drift apart.

allowed_methods <- c("RevRoute DelphiRF", "Naive DelphiRF", "Global DelphiRF")

check_requested_methods <- function(methods) {
  unknown_methods <- setdiff(methods, allowed_methods)
  if (length(unknown_methods)) {
    stop("Unsupported --methods entr(y/ies): ", paste(unknown_methods, collapse = ", "),
         ". This script only produces: ", paste(allowed_methods, collapse = ", "))
  }
}

# The installed DelphiRF must have the fitting contract this pipeline uses; returns revision_forecast()'s
# argument names.
check_delphirf_api <- function() {
  revision_args <- names(formals(DelphiRF::revision_forecast))
  required_revision_args <- c("model_backend", "log1p_scale", "revision_offset")
  missing_revision_args <- setdiff(required_revision_args, revision_args)
  for (helper in c("create_weight_anchors", "incomplete_test_rows", "adaptive_log1p_scale",
                   "add_log_transformed")) {
    if (!exists(helper, envir = asNamespace("DelphiRF"))) {
      missing_revision_args <- c(missing_revision_args, paste0(helper, "()"))
    }
  }
  if (length(missing_revision_args)) {
    stop("Installed DelphiRF is too old for this pipeline; revision_forecast() is missing: ",
         paste(missing_revision_args, collapse = ", "), ". Install the current DelphiRF release.")
  }
  # All pool fits of an origin in one call: DelphiRF::revision_forecast_multi() (DelphiRF main).
  if (!exists("revision_forecast_multi", envir = asNamespace("DelphiRF"), inherits = FALSE)) {
    stop("this DelphiRF has no revision_forecast_multi(); install DelphiRF's main branch: ",
         "remotes::install_github('cmu-delphi/DelphiRF')", call. = FALSE)
  }
  revision_args
}

# Whether DelphiRF's single and multi fits accept the extras-penalty arguments, and a check that a
# requested pivotal penalty can be honoured by the call that fits it.
check_extras_support <- function(revision_args) {
  has_extras <- "extras_penalty" %in% revision_args
  if ((naive_extras_penalty == "pivotal" || revroute_extras_penalty == "pivotal") && !has_extras) {
    stop("Pivotal extras penalties need a DelphiRF whose revision_forecast() has extras_penalty.")
  }
  # The pooled path passes the RevRoute penalty to revision_forecast_multi(), which
  # must accept it by name (a DelphiRF build can have it in revision_forecast() only).
  has_extras_multi <- "extras_penalty" %in% names(formals(DelphiRF::revision_forecast_multi))
  if (revroute_extras_penalty == "pivotal" && !has_extras_multi) {
    stop("--revroute-extras-penalty pivotal needs a DelphiRF whose revision_forecast_multi() ",
         "has extras_penalty.", call. = FALSE)
  }
  list(single = has_extras, multi = has_extras_multi)
}

# Select the extra-feature penalty independently for Naive and RevRoute DelphiRF.
# Pivotal uses the validated PIVC settings and forecast-time clipping; fixed keeps
# DelphiRF's fixed penalty. Pool construction itself is unaffected. Every other
# DelphiRF method (Global) always uses the fixed penalty.
method_extras_penalty <- function(method) {
  switch(method,
         "RevRoute DelphiRF" = revroute_extras_penalty,
         "Naive DelphiRF" = naive_extras_penalty,
         "fixed")
}

# The DelphiRF arguments of one penalty ("fixed" or "pivotal"), from fitting_settings.json; none when
# the installed DelphiRF call has no extras penalty.
extras_args <- function(penalty, supported) {
  if (!supported) return(list())
  setting <- fitting_settings$extras_penalties[[penalty]]
  if (identical(penalty, "pivotal")) {
    list(extras_penalty = "pivotal", extras_c = setting$extras_c,
         extras_clip = unlist(setting$extras_clip))
  } else {
    list(extras_penalty = "fixed", extras_clip = NULL)
  }
}

# The arguments every DelphiRF fit of `method` at origin `fold` gets, single or multi (`multi`): the
# model, its features and solver, the revision offset (independent of the penalty) and the method's
# extras penalty.
fit_policy_args <- function(method, fold, multi = FALSE) {
  c(list(
    smoothed_target = smoothed_target, lagged_term_list = lag_terms,
    temporal_resol = temporal_resol, lambda = fitting_settings$lambda,
    gamma = fitting_settings$gamma, lp_solver = lp_solver,
    value_type = value_type,
    model_save_dir = model_save_dir,
    indicator = "revroute_comparator", signal = method,
    training_end_date = as.character(schedule$test_date[[fold]]),
    training_days = schedule$training_days[[fold]],
    train_models = identical(model_mode, "train"),
    model_backend = model_backend),
    list(revision_offset = revision_offset),
    extras_args(method_extras_penalty(method),
                if (multi) extras_support$multi else extras_support$single))
}

# All pool fits of an origin in one revision_forecast_multi() call.
forecast_specs <- function(train_data, test_data, specs, n_cores, ...) {
  DelphiRF::revision_forecast_multi(
    train_data = train_data, test_data = test_data, specs = specs, taus = all_taus,
    save_models = if (keep_models) "per_fit" else "none", n_cores = n_cores, ...)
}
