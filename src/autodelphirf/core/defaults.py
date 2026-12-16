"""Load package-owned JSON configuration defaults."""
from __future__ import annotations

import json
from pathlib import Path

from .resources import load_resource, resource_path

# Shipped as package data (``autodelphirf/resources/``) rather than read
# out of a surrounding working directory, so the constants travel with the
# installed package. See ``resources.py``.
CONFIG_PATH = resource_path("pipeline_defaults.json")
DEFAULTS = load_resource("pipeline_defaults.json")

VERSION = DEFAULTS["version"]
# Shared defaults for calibration, reliability, and evaluation.
CALIBRATION_DEFAULTS = DEFAULTS.get("calibration_reliability", {})
EVALUATION_DEFAULTS = DEFAULTS.get("evaluation", {})


# The as-of value at a case's own lag on the same smoothing level as its
# target. A raw target (Ch. 2: f(Y_itL)) is carried forward from the raw
# provisional value Y_itl; a smoothed target from the smoothed one.
PROVISIONAL_COLUMNS = {"log_value_target": "log_value_raw",
                       "log_value_target_7dav": "log_value_7dav"}


def provisional_column(target_column: str) -> str:
    """The provisional (as-of) value column matching ``target_column``.

    A prepared dataset with its own target name keeps the as-of value column
    the input schema maps, ``log_value_7dav``.
    """
    return PROVISIONAL_COLUMNS.get(str(target_column), "log_value_7dav")


# The one place the working-scale -> original-scale inverse is defined, so
# every consumer (pipeline evaluation/export, calibration, the forecast ledger)
# agrees. DelphiRF models z = log1p(x / a), where x is the one value column as
# given (count, proportion or percentage alike) or num / max(denom, num, 1) for
# two columns, and a is the row's scale (log1p_scale column).
def within_bounds(values, upper_bound=None):
    """Reporting-scale ``values`` within the range DelphiRF allows: never negative, and at most
    ``upper_bound`` where it is set (one number or one per row of ``values``; NaN or None means no
    bound: DelphiRF sets 1 for a two-column fraction and none for one value column). A missing
    value stays missing."""
    import numpy as np
    values = np.asarray(values, float)
    bounded = np.maximum(values, 0.0)
    if upper_bound is not None:
        bound = np.asarray(upper_bound, float)
        if bound.ndim == 1 and values.ndim == 2:
            bound = bound[:, None]
        bounded = np.where(np.isnan(bound), bounded, np.minimum(bounded, bound))
    # A missing value stays missing rather than becoming the clamp bound.
    return np.where(np.isnan(values), np.nan, bounded)


def parse_stored_upper_bound(values, *, source="upper_bound"):
    """Read a stored bound without hiding a corrupt artifact.

    Missing values mean no bound. Every other value must already be numeric,
    finite and positive; numeric-looking strings are rejected just as they are
    by DelphiRF's preprocessing contract.
    """
    import math
    import numbers

    import numpy as np
    import pandas as pd

    def reject(value):
        raise ValueError(f"{source} must contain only positive finite numbers or missing values; "
                         f"got {value!r}")

    # A numeric (non-boolean) column, as every artifact AutoDelphiRF writes is read
    # back: check it whole rather than value by value.
    if (isinstance(values, pd.Series) and pd.api.types.is_numeric_dtype(values)
            and not pd.api.types.is_bool_dtype(values)):
        parsed = values.to_numpy(dtype=float, na_value=np.nan)
        bad = ~np.isnan(parsed) & ~(np.isfinite(parsed) & (parsed > 0))
        if bad.any():
            reject(values.iloc[int(np.flatnonzero(bad)[0])])
        return parsed
    raw = np.asarray(values, dtype=object)
    parsed = np.empty(raw.shape, dtype=float)
    for index, value in np.ndenumerate(raw):
        if pd.isna(value):
            parsed[index] = np.nan
        elif (isinstance(value, bool) or not isinstance(value, numbers.Real)
              or not math.isfinite(float(value)) or float(value) <= 0):
            reject(value)
        else:
            parsed[index] = float(value)
    return parsed


def parse_genuine_event(values, *, source="genuine_event") -> "pd.Series":
    """Strict Boolean event flags, with missing values treated as false.

    Prepared CSV and Parquet artifacts yield actual Boolean values. Text such
    as ``"False"`` is rejected instead of inheriting Python's incorrect
    ``bool("False") is True`` behavior.
    """
    import numpy as np
    import pandas as pd

    series = values if isinstance(values, pd.Series) else pd.Series(values)
    observed = series[series.notna()]
    valid = observed.map(lambda value: isinstance(value, (bool, np.bool_)))
    if not valid.all():
        value = observed.loc[~valid].iloc[0]
        raise ValueError(f"{source} must contain only Boolean or missing values; got {value!r}")
    return series.astype("boolean").fillna(False).astype(bool)


def to_reporting_scale(values, log1p_scale, upper_bound=None):
    """Invert DelphiRF's working scale ``z = log1p(x / a)`` as ``a * expm1(z)``.

    ``log1p_scale`` gives ``a``, one number or one per row of ``values``; the result is kept
    within ``upper_bound`` by :func:`within_bounds`.
    """
    import numpy as np
    values = np.asarray(values, float)
    if log1p_scale is None:
        raise ValueError("the working scale log1p(x / a) needs each row's log1p_scale (a)")
    shift = np.asarray(log1p_scale, float)
    if shift.ndim == 1 and values.ndim == 2:
        shift = shift[:, None]
    return within_bounds(shift * np.expm1(values), upper_bound)


#: RevRoute's second stage: one partition per quantile level, merging pools only while the
#: expected pinball loss of the quantile estimate falls (BV-Pinball-Q,
#: :mod:`autodelphirf.revroute.pooling.bv_pinball`). Earlier versions recorded it as
#: ``revroute_pool_rule: "quantile_adaptive"``; their other rule, ``"min_rows"`` (merging pools
#: below ``revroute_min_pool_rows`` training rows), has been removed.
REVROUTE_POOL_RULE = "quantile_adaptive"
MIN_ROWS_REMOVED = (
    'min_rows pooling (revroute_pool_rule "min_rows" and revroute_min_pool_rows) has been removed; '
    "RevRoute always pools by quantile (quantile_adaptive). Prepare the dataset again with the "
    "current version, or use an earlier AutoDelphiRF release to continue it.")


def check_recorded_pool_rule(record: dict, what: str) -> None:
    """Raise unless ``record`` (a dataset config or a preparation's case selection) used the
    quantile rule.

    A record that names ``revroute_pool_rule`` must name ``"quantile_adaptive"``. One that has
    ``revroute_min_pool_rows`` but no rule predates the rule option and ran min_rows pooling. A
    record with neither was written by this version, which records no rule.
    """
    rule = record.get("revroute_pool_rule")
    if rule is None and "revroute_min_pool_rows" in record:
        rule = "min_rows"
    if rule is not None and rule != REVROUTE_POOL_RULE:
        raise ValueError(f"{what} records revroute_pool_rule {rule!r}: {MIN_ROWS_REMOVED}")


def check_raw_pool_rule(raw: dict) -> None:
    """A raw dataset config may still name ``revroute_pool_rule: "quantile_adaptive"`` (and an
    ignored ``revroute_min_pool_rows``, which that rule never read); any other rule is an error."""
    rule = raw.get("revroute_pool_rule")
    if rule is not None and rule != REVROUTE_POOL_RULE:
        raise ValueError(f"raw dataset config revroute_pool_rule {rule!r}: {MIN_ROWS_REMOVED}")
#: Rounding step of the quantile_adaptive rule's revision targets, as a fraction of their
#: 10th-90th percentile spread (:func:`autodelphirf.revroute.pooling.bv_pinball.round_targets`).
#: 0 (the default) keeps pooling exact; a positive value (e.g. 0.001) speeds up signals whose
#: targets are nearly all distinct and may change pools whose merge decision is a near-tie.
DEFAULT_REVROUTE_POOL_RESOLUTION = 0.0


def check_pool_resolution(value) -> float:
    """``revroute_pool_resolution`` as a float in [0, 0.1], or ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 0.1:
        raise ValueError("revroute_pool_resolution must be a number from 0 (exact) to 0.1, "
                         f"got {value!r}")
    return float(value)
