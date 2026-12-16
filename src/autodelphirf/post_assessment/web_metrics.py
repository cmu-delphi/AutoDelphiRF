"""CSV score summaries for the web results view."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


_LOCATION_METRICS = {"ae": "absolute_error", "wis": "wis_reporting",
                     "ae_pct": "relative_error_pct", "wis_pct": "relative_wis_pct"}


def _group_means(data: pd.DataFrame, keys: list[str], columns: dict[str, str]) -> pd.DataFrame:
    """Each group's mean of every column (NaN skipped), one row per group in sorted key order, as
    ``data.groupby(keys, observed=True).agg(name=(source, "mean"))`` lays it out.

    pandas' grouped mean is not a function of the group's rows alone: the same rows can get a
    different last bit depending on which other groups share the frame. The web tables of a chunked
    backtest are assembled from location chunks, so they would differ from the whole-data tables.
    Here each group's sum is ``np.add.reduceat`` over the rows sorted stably by group: a sum of the
    group's own non-missing values in frame order, which depends on nothing else. The means agree
    with pandas' to rounding (a few 1e-16 relative)."""
    grouped = data.groupby(keys, observed=True, sort=True)
    index = grouped.size().index
    codes = grouped.ngroup().fillna(-1).to_numpy(np.int64)   # -1 (NaN from pandas): a missing key
    out = index.to_frame(index=False)
    for name, source in columns.items():
        values = data[source].to_numpy(float)
        rows = np.flatnonzero((codes >= 0) & ~np.isnan(values))
        rows = rows[np.argsort(codes[rows], kind="stable")]
        means = np.full(len(index), np.nan)
        if len(rows):
            group = codes[rows]
            starts = np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1]
            sums = np.add.reduceat(values[rows], starts)
            means[group[starts]] = sums / np.diff(np.r_[starts, len(rows)])
        out[name] = means
    return out


def _within_location(data: pd.DataFrame, groups: list[str]) -> pd.DataFrame | None:
    """Each location's mean score per group (the first stage of ``_location_quantile_summary``);
    None when there is nothing to summarize."""
    present = {name: source for name, source in _LOCATION_METRICS.items() if source in data}
    if not present or "geo_value" not in data:
        return None
    return _group_means(data, groups + ["geo_value"], present)


def _across_locations(within_location: pd.DataFrame | None, groups: list[str]) -> pd.DataFrame:
    """Median and 10th/90th percentiles across locations of the within-location means."""
    columns = groups + ["metric", "n_locations", "median", "q10", "q90"]
    if within_location is None:
        return pd.DataFrame(columns=columns)
    summaries = []
    for metric in _LOCATION_METRICS:
        if metric not in within_location:
            continue
        usable = within_location.dropna(subset=[metric])
        if usable.empty:
            continue
        summary = (usable.groupby(groups, observed=True)[metric]
                   .agg(n_locations="size", median="median",
                        q10=lambda values: values.quantile(.1),
                        q90=lambda values: values.quantile(.9))
                   .reset_index())
        summary["metric"] = metric
        summaries.append(summary)
    return (pd.concat(summaries, ignore_index=True)[columns]
            if summaries else pd.DataFrame(columns=columns))


def _location_quantile_summary(data: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Summarize raw-scale scores across locations after averaging within location.

    This keeps a large or densely observed location from contributing more weight
    than another location to the web evaluation bands.  Missing WIS values are
    expected for methods that do not issue a predictive distribution.
    """
    return _across_locations(_within_location(data, groups), groups)


_EARLY_COLUMNS = ["geo_value", "method", "metric", "maximum_lag", "n", "mean", "std",
                  "median", "q10", "q90"]


def _early_lag_location_parts(data: pd.DataFrame, maximum_lag: int = 14) -> dict[str, pd.DataFrame]:
    """``_early_lag_location_summary`` per metric, before concatenation (each row is one location)."""
    if "geo_value" not in data or "lag" not in data:
        return {}
    early = data[pd.to_numeric(data.lag, errors="coerce").le(maximum_lag)]
    summaries = {}
    for metric, source in _LOCATION_METRICS.items():
        if source not in early:
            continue
        usable = early.dropna(subset=[source])
        if usable.empty:
            continue
        summary = (usable.groupby(["geo_value", "method"], observed=True)[source]
                   .agg(n="size", std="std", median="median",
                        q10=lambda values: values.quantile(.1),
                        q90=lambda values: values.quantile(.9)).reset_index())
        # The mean from each location's own rows (``_group_means``), so location chunks give the same.
        summary.insert(3, "mean", _group_means(usable, ["geo_value", "method"], {"mean": source})["mean"])
        summary["metric"] = metric
        summary["maximum_lag"] = int(maximum_lag)
        summaries[metric] = summary
    return summaries


def _early_lag_location_summary(data: pd.DataFrame, maximum_lag: int = 14) -> pd.DataFrame:
    """Robust score and variability by location for the early-reporting comparison.

    One row represents one location, method, and score. The web uses the
    median and 10th--90th percentiles across matched cases at observed
    reporting lags no greater than ``maximum_lag``. Mean and standard
    deviation remain in the audit table but are not used for the chart because
    forecast errors are nonnegative and can be extremely heavy-tailed.
    """
    return _concat_early([_early_lag_location_parts(data, maximum_lag)])


def _concat_early(parts: list[dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Metric by metric, the location rows of every part (parts in location order)."""
    frames = [part[metric] for metric in _LOCATION_METRICS for part in parts if metric in part]
    return (pd.concat(frames, ignore_index=True)[_EARLY_COLUMNS]
            if frames else pd.DataFrame(columns=_EARLY_COLUMNS))


def _matched(data: pd.DataFrame, method_count: int | None = None) -> pd.DataFrame:
    """Cases that every method scored (``method_count`` methods; default: those in ``data``)."""
    keys = ["fold", "geo_value", "reference_date", "report_date", "lag"]
    if data.empty:
        matched = data.copy()
    else:
        groups = data.groupby(keys, observed=True)
        count = data.method.nunique() if method_count is None else method_count
        complete = (groups.method.nunique().eq(count) &
                    groups.model_available.all())
        matched = data[pd.MultiIndex.from_frame(data[keys]).isin(complete[complete].index)].copy()
    matched["cutoff"] = pd.to_datetime(matched["cutoff"])
    return matched


def web_metric_parts(data: pd.DataFrame, method_count: int | None = None) -> dict:
    """The location-level parts of the web tables. Every case and location mean lies within one
    location, so the parts of location chunks (all origins each), combined in location order by
    :func:`combine_web_metric_parts`, give the tables of the whole data."""
    matched = _matched(data, method_count)
    return {"by_lag": _within_location(matched, ["lag", "method"]),
            "by_origin_lag": _within_location(matched, ["cutoff", "lag", "method"]),
            "by_location": _early_lag_location_parts(matched, maximum_lag=14)}


def combine_web_metric_parts(parts: list[dict]) -> dict[str, pd.DataFrame]:
    def within(name):
        frames = [part[name] for part in parts if part[name] is not None]
        if not frames:
            return None
        # A chunk with no matched case adds no row; leaving its empty frame out keeps the dtypes.
        filled = [frame for frame in frames if len(frame)]
        return pd.concat(filled, ignore_index=True) if len(filled) > 1 else (filled or frames)[0]
    return {"web_metrics_by_lag": _across_locations(within("by_lag"), ["lag", "method"]),
            "web_metrics_by_origin_lag": _across_locations(within("by_origin_lag"),
                                                           ["cutoff", "lag", "method"]),
            "web_metrics_by_location": _concat_early([part["by_location"] for part in parts])}


def write_web_tables(outputs: dict[str, pd.DataFrame], output: Path) -> None:
    tables = Path(output) / "web_tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(tables / f"{name}.csv", index=False)


def write_web_metrics(data: pd.DataFrame, output: Path) -> None:
    """Save three CSV score summaries for the web results view."""
    write_web_tables(combine_web_metric_parts([web_metric_parts(data)]), output)
