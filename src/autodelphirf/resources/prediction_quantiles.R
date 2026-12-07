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
