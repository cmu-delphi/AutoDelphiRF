#!/usr/bin/env Rscript
# Assemble the raw fit outputs of a batched DelphiRF fit (models/batched_fit.py), with the same assembly
# train_delphirf.R uses, into one prediction file.
#   Rscript assemble_delphirf_parts.R OUTPUT QUANTILE_POOLS TAUS PARTS.rds [PARTS.rds ...]
suppressPackageStartupMessages(library(data.table))
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "prediction_quantiles.R"), local = TRUE)
output <- args[[1]]
quantile_pools <- identical(tolower(args[[2]]), "true")
taus <- sort(as.numeric(strsplit(args[[3]], "[,;[:space:]]+")[[1]]))
parts <- unlist(lapply(args[-(1:3)], readRDS), recursive = FALSE)
result <- if (length(parts)) assemble_prediction_parts(parts, quantile_pools, taus) else empty_prediction_table(taus)
write_predictions_atomically(result, output)
message("Wrote ", nrow(result), " assembled rows to ", output)
