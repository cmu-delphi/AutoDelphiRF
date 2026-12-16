# Changelog

## Unreleased

### Working scale

- Requires a DelphiRF version with `log1p_scale`. Every value is modelled as
  `z = log1p(x / a)` and returned as `a * expm1(z)`. Each row's `a` is recorded
  in a `log1p_scale` column of the prepared triangle, the cases, the predictions
  and the forecast ledger.
- By default `a` is adaptive: for each location, the median positive genuine
  release. Training, cases, RevRoute pooling and calibration reset it at each
  forecast origin from the releases reported by then, so later releases never
  affect a forecast. County mode's batched fits load only some of each
  location's lags, and the chunked backtest's slices drop releases before the
  training window. Both are therefore given every location's releases up to
  the cutoff (`--scale-releases` for R), so they use the same `a`, and give the
  same forecasts, as the whole-triangle run.
  `preprocessing.log1p_scale` in a raw config, or
  `--log1p-scale`, fixes it.
- `log1p_scale` is part of the analysis contract, so an update keeps the first
  run's choice and refuses a different one.

### Value columns

- Preparation selects the value columns exactly as DelphiRF's
  `data_preprocessing()` does, and gives DelphiRF's warnings once per run
  instead of once per location:
  - `count` uses the first column, warning when there are more.
  - `fraction` uses one column directly, or the first two as numerator and
    denominator. With more than two it warns that only the first two are
    used. With two or more it warns which column is the numerator and which
    the denominator.
  - Earlier versions refused anything else.
- One column is used as given (count, rate or percentage). Predictions are
  never negative and, by default, have no upper bound.
- Two columns are forecast as `num / max(denom, num, 1)`. Predictions are in
  `[0, 1]`, and the triangle records this bound in an `upper_bound` column.
- `preprocessing.upper_bound` / `--upper-bound` (DelphiRF's `upper_bound`) sets
  an upper limit, for example 100 for a percentage; null keeps DelphiRF's
  default (1 for two columns, none for one). DelphiRF caps reported values at it
  before the log1p transformation and every predicted quantile after the
  inverse; AutoDelphiRF also caps the reporting-scale quantiles it takes from
  DelphiRF. Frozen by the analysis contract; needs a DelphiRF with
  `upper_bound`.
- Unchanged: preparation still drops releases whose denominator is not
  positive, and numerator and denominator averages, lags and targets are still
  built per component.

### Removed

- `working_scale` (and the older `value_transform`), both the dataset-config
  field and the output column. So are the inverses of triangles from older
  DelphiRF versions (`log(x + 1)` and `log(num + 1) - log(denom + 1)`).
  - A dataset file that sets `working_scale` is refused.
  - A triangle without a `log1p_scale` column must be prepared again.
  - With two value columns, `a = 1` does not reproduce the earlier
    `log(num + 1) - log(denom + 1)` results.
- Run manifests and post-assessment summaries no longer record
  `working_scale`.
- Working-scale WIS is no longer scored. `wis_working` is gone from the
  predictions and the forecast ledger (dropped from an earlier ledger when its
  truth is refreshed), and `cal_wis_working` from the calibration tables.
  WIS is reported on the reporting scale (`wis_reporting`, `cal_wis_reporting`).
  The working-scale quantiles, `truth_working` and `absolute_error_working`
  remain.
- `core.defaults.to_reporting_scale(values, log1p_scale, upper_bound=None)`
  replaces `to_reporting_scale(values, working_scale)`.
  `refresh_forecast_ledger_truth`, `prospective_calibration` and
  `prospective_quantile_mapping` no longer take a `working_scale` argument.
