"""DelphiRF's working scale ``z = log1p(x / a)`` at a forecast origin.

A triangle prepared by the current DelphiRF records each row's scale ``a`` in
its ``log1p_scale`` column. By default ``a`` is adaptive: for each location, the
median positive genuine release (``value_raw``). Preparation takes it from the
whole archive, so at a forecast origin it is reset from the releases reported
by then, and every log feature is re-expressed on that scale; later releases
then never reach an earlier forecast. The training driver does the same in R
(``train_delphirf.R``), with DelphiRF's own ``adaptive_log1p_scale()`` and
``add_log_transformed()``; this module mirrors them for the Python stages
(cases, pooling, RED), and ``tests/test_log_scale.py`` checks that the two agree.

A dataset prepared with a fixed ``log1p_scale`` marks it in ``log1p_scale_fixed``;
its scale is never reset.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .defaults import parse_genuine_event

LEVEL_COLUMNS = ("value_raw", "value_7dav", "value_target", "value_target_7dav")
_LAGGED = re.compile(r"^value_7dav_lag(\d+)$")


def is_scaled(frame: pd.DataFrame) -> bool:
    """Whether ``frame`` is on the log1p(x / a) scale (it has a ``log1p_scale`` column)."""
    return "log1p_scale" in frame.columns


def is_fixed(frame: pd.DataFrame) -> bool:
    return "log1p_scale_fixed" in frame.columns and bool(
        frame["log1p_scale_fixed"].fillna(False).astype(bool).any())


def adaptive_log1p_scale(values) -> float:
    """DelphiRF's ``adaptive_log1p_scale()``: the median finite positive value, else 1."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.median(x)) if x.size else 1.0


def released_by(prepared: pd.DataFrame, cutoff) -> pd.DataFrame:
    """The releases a location's adaptive scale at ``cutoff`` is measured from: its genuine
    releases reported on or before the cutoff (``geo_value``, ``value_raw``)."""
    genuine = parse_genuine_event(prepared["genuine_event"], source="prepared genuine_event")
    released = genuine & (pd.to_datetime(prepared["report_date"]) <= pd.Timestamp(cutoff))
    return prepared.loc[released, ["geo_value", "value_raw"]]


def scales_at_cutoff(prepared: pd.DataFrame, cutoff, releases: pd.DataFrame | None = None) -> pd.Series:
    """Each location's scale at ``cutoff``, indexed by ``geo_value``.

    Adaptive: the median positive ``value_raw`` of the location's genuine
    releases reported on or before the cutoff (1 without one). Fixed: the
    recorded scale. ``releases`` (see :func:`released_by`) supplies those
    releases when ``prepared`` holds only part of each location's history, as
    the chunked backtest's slices do.
    """
    if is_fixed(prepared):
        return prepared.groupby("geo_value", sort=False)["log1p_scale"].first()
    released = released_by(prepared, cutoff) if releases is None else releases
    scales = released.groupby("geo_value", sort=False)["value_raw"].agg(adaptive_log1p_scale)
    return scales.reindex(pd.unique(prepared["geo_value"])).fillna(1.0)


def rescale(frame: pd.DataFrame, shift) -> pd.DataFrame:
    """DelphiRF's ``add_log_transformed()`` with one scale per row of ``frame``.

    Recomputes ``log_<column>`` for the level and lagged value columns present
    and ``log_delta_value_7dav_lag<k>`` from the matching start values, and
    records the scale in ``log1p_scale``.
    """
    shift = np.asarray(shift, float)
    out = frame.copy()
    columns = [c for c in LEVEL_COLUMNS if c in out]
    lags = [int(m.group(1)) for c in out.columns if (m := _LAGGED.match(c))]
    columns += [f"value_7dav_lag{k}" for k in lags]
    for column in columns:
        out[f"log_{column}"] = np.log1p(pd.to_numeric(out[column], errors="coerce") / shift)
    for k in lags:
        start = f"value_7dav_start_lag{k}"
        if start in out:
            out[f"log_delta_value_7dav_lag{k}"] = (
                out[f"log_value_7dav_lag{k}"]
                - np.log1p(pd.to_numeric(out[start], errors="coerce") / shift))
    out["log1p_scale"] = shift
    return out


def rescale_at_cutoff(frame: pd.DataFrame, prepared: pd.DataFrame, cutoff,
                      releases: pd.DataFrame | None = None) -> pd.DataFrame:
    """``frame``'s rows on their locations' scales at ``cutoff`` (see :func:`scales_at_cutoff`).

    ``prepared`` (or ``releases``) supplies the releases the scales are
    measured from; a frame not on the log1p(x / a) scale is returned unchanged.
    """
    # Recomputed even for a fixed scale, as train_delphirf.R does: the triangle's
    # own log columns went through a CSV round trip.
    if not is_scaled(prepared) or not is_scaled(frame) or frame.empty:
        return frame
    scales = scales_at_cutoff(prepared, cutoff, releases)
    shift = frame["geo_value"].map(scales).fillna(1.0).to_numpy(float)
    return rescale(frame, shift)


__all__ = ["adaptive_log1p_scale", "is_fixed", "is_scaled", "released_by", "rescale",
           "rescale_at_cutoff", "scales_at_cutoff"]
