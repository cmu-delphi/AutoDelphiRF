#!/usr/bin/env Rscript
#
# Generate website/reference/r-delphirf.qmd from DelphiRF's Rd documentation.
#
#   usage: Rscript website/scripts/gen_r_reference.R DELPHIRF_CHECKOUT [SOURCE_LABEL]
#
# DELPHIRF_CHECKOUT is a checkout of https://github.com/cmu-delphi/DelphiRF at
# the revision AutoDelphiRF installs (the README pins `refactor-clean`).
# SOURCE_LABEL names that revision on the page, e.g.
# "cmu-delphi/DelphiRF@refactor-clean (commit e78b4e5)".
#
# The website build does not install R, so the generated page is committed.
# Re-run this script whenever the pinned DelphiRF revision changes.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("usage: gen_r_reference.R DELPHIRF_CHECKOUT [SOURCE_LABEL]")
checkout <- normalizePath(args[[1]])
label <- if (length(args) >= 2L) args[[2]] else checkout
script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)[1]
website <- dirname(dirname(normalizePath(sub("^--file=", "", script_arg))))
output <- file.path(website, "reference", "r-delphirf.qmd")

# How each documented object relates to AutoDelphiRF. "called" objects are
# invoked by AutoDelphiRF's R bridges (resources/prepare_triangle.R and
# resources/train_delphirf.R); "r-only" objects belong to the standalone R
# package workflow.
groups <- list(
  list(title = "Functions called by AutoDelphiRF",
       text = paste(
         "AutoDelphiRF's R bridges call these functions directly. Their arguments are",
         "set by AutoDelphiRF from the resolved configuration; the bridge that calls",
         "each function is noted under its title."),
       access = "called",
       topics = c(data_preprocessing = "prepare_triangle.R",
                  revision_forecast = "train_delphirf.R",
                  create_weight_anchors = "train_delphirf.R",
                  add_weights_related = "train_delphirf.R",
                  create_params_list = "train_delphirf.R (as DelphiRF:::create_params_list)",
                  constants = "train_delphirf.R (TEST_LAG_GROUPS_DAILY / _WEEKLY)")),
  list(title = "Estimation, prediction, and scoring",
       text = paste(
         "Used inside revision_forecast(); AutoDelphiRF reaches them through that call",
         "rather than directly."),
       access = "indirect",
       topics = c(fit_quantreg_lasso = "", predict.delphirf_quantreg_lasso = "",
                  coef.delphirf_quantreg_lasso = "", get_model = "", get_prediction = "",
                  rearrange_quantile_predictions = "", exponentiate_preds = "",
                  evaluate = "", incomplete_test_rows = "")),
  list(title = "Feature construction",
       text = "Steps performed by data_preprocessing().",
       access = "indirect",
       topics = c(fill_missing_updates = "", add_7davs = "", add_lagged_terms = "",
                  create_target_lookup = "", add_log_transformed = "",
                  add_params_for_dates = "", add_dayofweek = "", add_weekofmonth = "")),
  list(title = "Standalone R workflows",
       text = paste(
         "High-level interfaces of the R package for users working directly in R.",
         "AutoDelphiRF does not call them; it performs its own rolling calendar, pooling,",
         "and assessment around revision_forecast()."),
       access = "r-only",
       topics = c(delphirf_nowcast = "", delphirf_backtest = "",
                  delphirf_nowcast_preprocessed = "", cv_revision_forecast = "",
                  data_filteration = "", ma_dph = ""))
)

badge <- c(called = '<span class="ref-badge public">called by AutoDelphiRF</span>',
           indirect = '<span class="ref-badge internal">used internally</span>',
           "r-only" = '<span class="ref-badge r-only">R package only</span>')

tag <- function(x) sub("^\\\\", "", attr(x, "Rd_tag") %||% "")
`%||%` <- function(a, b) if (is.null(a)) b else a

# Convert an Rd fragment to Markdown text.
md <- function(x, verbatim = FALSE) {
  if (is.character(x)) {
    text <- paste(x, collapse = "")
    return(if (verbatim) text else gsub("([*_])", "\\\\\\1", text))
  }
  t <- tag(x)
  inner <- function(v = verbatim) paste(vapply(x, md, "", verbatim = v), collapse = "")
  switch(t,
    code = , samp = , var = , env = , option = , file = , command = , pkg = ,
    dQuote = , sQuote = {
      body <- paste(vapply(x, md, "", verbatim = TRUE), collapse = "")
      if (t %in% c("dQuote", "sQuote")) paste0("“", inner(), "”")
      else if (t == "pkg") paste0("**", body, "**")
      else paste0("`", gsub("`", "", trimws(body)), "`")
    },
    link = {
      body <- paste(vapply(x, md, "", verbatim = TRUE), collapse = "")
      paste0("`", body, "`")
    },
    href = paste0("[", md(x[[2]]), "](", paste(unlist(x[[1]]), collapse = ""), ")"),
    url = { u <- paste(unlist(x), collapse = ""); paste0("<", u, ">") },
    emph = paste0("*", inner(), "*"),
    strong = , bold = paste0("**", inner(), "**"),
    eqn = paste0("$", paste(unlist(x[[1]]), collapse = ""), "$"),
    deqn = paste0("\n\n$$", paste(unlist(x[[1]]), collapse = ""), "$$\n\n"),
    itemize = , enumerate = {
      parts <- character(); current <- character()
      for (el in x) {
        if (tag(el) == "item") {
          if (length(current)) parts <- c(parts, paste(current, collapse = ""))
          current <- character()
        } else current <- c(current, md(el, verbatim))
      }
      if (length(current)) parts <- c(parts, paste(current, collapse = ""))
      parts <- trimws(gsub("\\s+", " ", parts))
      parts <- parts[nzchar(parts)]
      marker <- if (t == "enumerate") "1." else "-"
      paste0("\n\n", paste0(marker, " ", parts, collapse = "\n"), "\n\n")
    },
    describe = {
      items <- Filter(function(el) tag(el) == "item", x)
      paste0("\n\n", paste(vapply(items, function(it)
        paste0("- **", trimws(md(it[[1]])), "**: ",
               trimws(gsub("\\s+", " ", md(it[[2]])))), ""), collapse = "\n"), "\n\n")
    },
    dots = "...", ldots = "...", R = "R", cr = "\n", tab = "  ",
    method = paste0(md(x[[1]], TRUE)),
    S3method = paste0(md(x[[1]], TRUE)),
    item = "",
    COMMENT = "",
    preformatted = paste0("\n\n```r\n", inner(TRUE), "\n```\n\n"),
    inner()
  )
}

clean_paragraphs <- function(text) {
  text <- gsub("[ \t]*\n[ \t]*", "\n", text)
  text <- gsub("\n{3,}", "\n\n", text)
  # Single newlines inside a paragraph become spaces, but list items and
  # display maths keep their own lines.
  text <- gsub("([^\n])\n(?![-\n$]|1\\. |```)", "\\1 ", text, perl = TRUE)
  trimws(text)
}

section <- function(rd, name) {
  hit <- Filter(function(el) tag(el) == name, rd)
  if (!length(hit)) return(NULL)
  hit[[1]]
}

usage_text <- function(rd) {
  u <- section(rd, "usage")
  if (is.null(u)) return(NULL)
  text <- paste(vapply(u, md, "", verbatim = TRUE), collapse = "")
  text <- gsub("\\\\method\\{(\\w+)\\}\\{([^}]+)\\}", "\\1", text)
  trimws(gsub("\n{2,}", "\n", text))
}

arguments_table <- function(rd) {
  a <- section(rd, "arguments")
  if (is.null(a)) return(NULL)
  items <- Filter(function(el) tag(el) == "item", a)
  rows <- vapply(items, function(it) {
    name <- trimws(paste(vapply(it[[1]], md, "", verbatim = TRUE), collapse = ""))
    desc <- clean_paragraphs(md(it[[2]]))
    desc <- gsub("\n+", " ", desc)
    desc <- gsub("\\|", "\\\\|", desc)
    paste0("| `", name, "` | ", desc, " |")
  }, "")
  c("| Argument | Description |", "|---|---|", rows)
}

render_topic <- function(file, access, caller) {
  rd <- tools::parse_Rd(file)
  name <- trimws(paste(unlist(section(rd, "name")), collapse = ""))
  title <- clean_paragraphs(md(section(rd, "title")))
  out <- c(paste0("### `", name, "` ", badge[[access]], " {#", gsub("[^a-z0-9]+", "-", tolower(name)), "}"),
           "", paste0("**", title, "**"), "")
  if (nzchar(caller)) out <- c(out, paste0("*Called from* `", caller, "`."), "")
  desc <- section(rd, "description")
  if (!is.null(desc)) out <- c(out, clean_paragraphs(md(desc)), "")
  usage <- usage_text(rd)
  if (!is.null(usage) && nzchar(usage)) out <- c(out, "```r", usage, "```", "")
  args_tab <- arguments_table(rd)
  if (!is.null(args_tab)) out <- c(out, args_tab, "")
  details <- section(rd, "details")
  if (!is.null(details)) out <- c(out, "**Details.**", "", clean_paragraphs(md(details)), "")
  value <- section(rd, "value")
  if (!is.null(value)) out <- c(out, paste0("**Value.** ", clean_paragraphs(md(value))), "")
  fmt <- section(rd, "format")
  if (!is.null(fmt)) out <- c(out, paste0("**Format.** ", clean_paragraphs(md(fmt))), "")
  out
}

description <- read.dcf(file.path(checkout, "DESCRIPTION"))
lines <- c(
  "---",
  'title: "DelphiRF R reference"',
  'description: "The R functions of the DelphiRF modeling framework that underpin AutoDelphiRF, generated from the package documentation."',
  "---",
  "",
  "<!-- Generated by website/scripts/gen_r_reference.R. Do not edit by hand. -->",
  "",
  "::: {.callout-note appearance=\"simple\"}",
  paste0("Generated from the Rd documentation of DelphiRF ", description[1, "Version"],
         ", ", label, ". To regenerate, see the [developer guide](../developers/index.qmd#regenerating-the-r-reference)."),
  ":::",
  "",
  paste("AutoDelphiRF does not reimplement DelphiRF's statistical model. Its R bridges call the",
        "installed DelphiRF package to build prepared reporting triangles and to fit and",
        "apply the quantile-regression models.",
        "This page documents the DelphiRF functions involved, marked by how they are reached:"),
  "",
  paste("-", badge[["called"]], "invoked directly by AutoDelphiRF's R bridges, with arguments AutoDelphiRF sets;"),
  paste("-", badge[["indirect"]], "reached through those calls;"),
  paste("-", badge[["r-only"]], "available when using DelphiRF directly in R, not part of an AutoDelphiRF run."),
  "",
  paste("DelphiRF exports further low-level helpers that are not listed here. Like AutoDelphiRF,",
        "DelphiRF is development-stage software (version", description[1, "Version"],
        "), and its exported functions are not yet a stable interface."),
  "")
for (group in groups) {
  lines <- c(lines, paste("##", group$title), "", group$text, "")
  for (topic in names(group$topics)) {
    file <- file.path(checkout, "man", paste0(topic, ".Rd"))
    if (!file.exists(file)) stop("no Rd file for ", topic, " in ", checkout)
    lines <- c(lines, render_topic(file, group$access, group$topics[[topic]]))
  }
}
writeLines(lines, output)
message("Wrote ", output)
