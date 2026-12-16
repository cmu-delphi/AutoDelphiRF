"""DelphiRF's working scale log1p(x / a), with a set at each forecast origin."""
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autodelphirf.core.defaults import parse_stored_upper_bound, to_reporting_scale
from autodelphirf.core.history import rolling_completed_training
from autodelphirf.core.quantiles import QUANTILE_TAUS
from autodelphirf.core.log_scale import adaptive_log1p_scale, rescale, scales_at_cutoff
from autodelphirf.workflow.case_construction import build_cases
from autodelphirf.workflow.prediction_standardization import _method_rows, check_scaled

from test_end_to_end import requires_delphirf


def scaled_triangle() -> pd.DataFrame:
    """Two locations on very different levels, each released at lags 0-2."""
    rows = []
    for geo, level in (("small", 10.0), ("large", 1000.0)):
        for day in range(12):
            reference = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)
            for lag in range(3):
                raw = level * (day + 1) * (0.5 + 0.25 * lag)
                rows.append({
                    "geo_value": geo, "reference_date": reference,
                    "report_date": reference + pd.Timedelta(days=lag), "lag": lag,
                    "target_date": reference + pd.Timedelta(days=3),
                    "genuine_event": True, "value_raw": raw, "value_7dav": raw,
                    "value_7dav_lag7": raw * 0.9, "value_7dav_start_lag7": raw * 0.5,
                    "value_target": level * (day + 1), "value_target_7dav": level * (day + 1)})
    prepared = pd.DataFrame(rows)
    # As data_preprocessing() leaves it: the whole archive's scale per location.
    whole = prepared.groupby("geo_value").value_raw.agg(adaptive_log1p_scale)
    return rescale(prepared, prepared.geo_value.map(whole).to_numpy(float))


def test_adaptive_log1p_scale_is_the_median_positive_value():
    assert adaptive_log1p_scale([0, np.nan, np.inf, 2, 4, 10]) == 4
    assert adaptive_log1p_scale([0, 1, 3, 5]) == 3
    assert adaptive_log1p_scale([0, 0, np.nan]) == 1


def test_reporting_scale_is_a_times_expm1_bounded_by_the_row():
    shift = np.array([10.0, 1000.0])
    working = np.log1p(np.array([[0.5, 2.0], [0.001, 0.02]]))
    np.testing.assert_allclose(to_reporting_scale(working, shift),
                               [[5.0, 20.0], [1.0, 20.0]])
    np.testing.assert_allclose(
        to_reporting_scale(np.array([-1.0, np.log1p(500.0)]),
                           np.array([0.01, 0.01]), upper_bound=np.array([1.0, 1.0])),
        [0.0, 1.0])
    # One value column has no upper bound: a percentage of 6 stays 6.
    np.testing.assert_allclose(
        to_reporting_scale(np.log1p(np.array([6.0, 0.5])), [1.0, 1.0],
                           upper_bound=np.array([np.nan, 1.0])),
        [6.0, 0.5])
    assert np.isnan(to_reporting_scale(np.array([np.nan]), [1.0]))[0]
    with pytest.raises(ValueError, match="log1p_scale"):
        to_reporting_scale(np.array([1.0]), None)


def test_stored_upper_bounds_are_strictly_numeric_positive_or_missing():
    np.testing.assert_equal(parse_stored_upper_bound(pd.Series([1, 2.5, np.nan])),
                            [1.0, 2.5, np.nan])
    for bad in ("100", -1, 0, np.inf, True):
        with pytest.raises(ValueError, match="positive finite numbers"):
            parse_stored_upper_bound(pd.Series([bad]), source="test upper_bound")
    # Whole numeric columns take the vectorized path; the same values are rejected.
    np.testing.assert_equal(parse_stored_upper_bound(pd.Series([100, np.nan, 1], dtype="Float64")),
                            [100.0, np.nan, 1.0])
    for bad in ([1.0, -1.0], [np.nan, 0.0], [2.0, np.inf], [True, False]):
        with pytest.raises(ValueError, match="positive finite numbers"):
            parse_stored_upper_bound(pd.Series(bad))


def test_scales_at_a_cutoff_use_only_the_releases_reported_by_then():
    prepared = scaled_triangle()
    cutoff = pd.Timestamp("2024-01-05")
    scales = scales_at_cutoff(prepared, cutoff)
    for geo in ("small", "large"):
        known = prepared[(prepared.geo_value == geo) & (prepared.report_date <= cutoff)]
        assert scales[geo] == np.median(known.value_raw[known.value_raw > 0])
    # Changing a later release changes neither the scales nor the training rows.
    later = prepared.report_date > cutoff
    altered = prepared.copy()
    altered.loc[later, "value_raw"] *= 7
    pd.testing.assert_series_equal(scales_at_cutoff(altered, cutoff), scales)
    training = rolling_completed_training(prepared, cutoff, 30)
    pd.testing.assert_frame_equal(
        training, rolling_completed_training(altered, cutoff, 30).loc[training.index])
    assert np.allclose(training.log1p_scale, training.geo_value.map(scales))
    np.testing.assert_allclose(training.log_value_target_7dav,
                               np.log1p(training.value_target_7dav / training.log1p_scale))


def test_a_slice_given_the_releases_has_the_whole_triangles_scales():
    # The chunked backtest's slice drops the releases before its training window;
    # given every release reported by the cutoff, it rescales exactly as the whole triangle.
    from autodelphirf.core.log_scale import released_by
    prepared = scaled_triangle()
    cutoff = pd.Timestamp("2024-01-09")
    window = prepared[pd.to_datetime(prepared.target_date) > pd.Timestamp("2024-01-06")]
    assert not scales_at_cutoff(window, cutoff).equals(scales_at_cutoff(prepared, cutoff))
    releases = released_by(prepared, cutoff)
    pd.testing.assert_series_equal(scales_at_cutoff(window, cutoff, releases),
                                   scales_at_cutoff(prepared, cutoff).loc[pd.unique(window.geo_value)])
    whole = rolling_completed_training(prepared, cutoff, 3)
    pd.testing.assert_frame_equal(rolling_completed_training(window, cutoff, 3, releases), whole)


def test_cases_are_on_their_locations_scale_at_their_cutoff():
    prepared = scaled_triangle()
    schedule = pd.DataFrame({"test_date": pd.to_datetime(["2024-01-05", "2024-01-09"]),
                             "experiment_end_date": pd.to_datetime(["2024-01-15"] * 2),
                             "training_days": [30, 30], "target_lag": [3, 3],
                             "target_column": ["log_value_target_7dav"] * 2})
    cases = build_cases(prepared, schedule, True)
    check_scaled(prepared, SimpleNamespace(name="example"))
    # A triangle from an older DelphiRF (no log1p_scale column) is refused.
    with pytest.raises(ValueError, match="older DelphiRF"):
        check_scaled(prepared.drop(columns="log1p_scale"), SimpleNamespace(name="example"))
    for cutoff, rows in cases.groupby("cutoff"):
        scales = scales_at_cutoff(prepared, cutoff)
        assert np.allclose(rows.log1p_scale, rows.geo_value.map(scales))
        source = rows.merge(prepared, on=["geo_value", "reference_date", "report_date", "lag"],
                            suffixes=("", "_prepared"))
        np.testing.assert_allclose(source.truth,
                                   np.log1p(source.value_target_7dav / source.log1p_scale))
        np.testing.assert_allclose(source.Null, np.log1p(source.value_7dav / source.log1p_scale))
        np.testing.assert_allclose(source.log_value_7dav,
                                   np.log1p(source.value_7dav / source.log1p_scale))
    # The two origins differ, because the second knows more releases.
    assert cases.groupby("cutoff").log1p_scale.max().nunique() == 2


def test_method_rows_return_each_case_with_its_own_scale():
    wide = pd.DataFrame({
        "fold": [1, 1], "cutoff": pd.to_datetime(["2024-01-01"] * 2), "geo_value": ["a", "b"],
        "reference_date": pd.to_datetime(["2023-12-31"] * 2),
        "report_date": pd.to_datetime(["2024-01-01"] * 2),
        "target_date": pd.to_datetime(["2024-01-07"] * 2), "lag": [1, 1],
        "truth": np.log1p([2.0, 0.5]), "Null": np.log1p([1.0, 0.25]), "log1p_scale": [10.0, 0.01]})
    quantiles = np.tile(np.log1p(np.linspace(0.5, 3.0, 9)), (2, 1))
    config = SimpleNamespace(name="example")
    # Two-column fractions: bounded by 1.
    rows = _method_rows(wide.assign(upper_bound=1.0), "delphirf", np.log1p([1.5, 0.75]),
                        quantiles, config)
    np.testing.assert_allclose(rows.truth, [1.0, 0.005])
    np.testing.assert_allclose(rows.prediction, [1.0, 0.0075])
    np.testing.assert_allclose(rows.provisional_value, [1.0, 0.0025])
    assert rows.log1p_scale.tolist() == [10.0, 0.01]
    # One value column (no bound): the same working values return above 1.
    rows = _method_rows(wide.assign(upper_bound=np.nan), "delphirf", np.log1p([1.5, 0.75]),
                        quantiles, config)
    np.testing.assert_allclose(rows.truth, [20.0, 0.005])
    np.testing.assert_allclose(rows.prediction, [15.0, 0.0075])
    missing = SimpleNamespace(name="example")
    with pytest.raises(ValueError, match="no log1p_scale"):
        _method_rows(wide.drop(columns="log1p_scale"), "delphirf", np.log1p([1.5, 0.75]),
                     quantiles, missing)


def test_every_reporting_scale_quantile_is_within_the_row_bound():
    # The bound applies after the inverse transform to every quantile, whether this module
    # inverts them or takes DelphiRF's reporting-scale values as they are.
    wide = pd.DataFrame({
        "fold": [1, 1, 1], "cutoff": pd.to_datetime(["2024-01-01"] * 3), "geo_value": ["a", "b", "c"],
        "reference_date": pd.to_datetime(["2023-12-31"] * 3),
        "report_date": pd.to_datetime(["2024-01-01"] * 3),
        "target_date": pd.to_datetime(["2024-01-07"] * 3), "lag": [1, 1, 1],
        "truth": np.log1p([40.0, 50.0, 60.0]), "Null": np.log1p([30.0] * 3),
        "log1p_scale": [1.0] * 3, "upper_bound": [100.0, 45.0, np.nan]})
    levels = np.linspace(20.0, 160.0, 9)                 # quantiles 20 .. 160 on the reporting scale
    working = np.tile(np.log1p(levels), (3, 1))
    config = SimpleNamespace(name="example")
    inverted = _method_rows(wide, "delphirf", np.log1p([150.0] * 3), working, config)
    supplied = _method_rows(wide, "delphirf", np.log1p([150.0] * 3), working, config,
                            point_raw=np.array([150.0] * 3),
                            quantiles_raw=np.tile(levels, (3, 1)))
    q = [f"q{tau:g}" for tau in QUANTILE_TAUS]
    for rows in (inverted, supplied):
        np.testing.assert_allclose(rows[q].to_numpy(float),
                                   [np.minimum(levels, 100), np.minimum(levels, 45), levels])
        np.testing.assert_allclose(rows.prediction, [100.0, 45.0, 150.0])
        # Working-scale quantiles are untouched.
        np.testing.assert_allclose(rows[[f"{c}_working" for c in q]].to_numpy(float), working)


@requires_delphirf
def test_python_scale_matches_delphirf(tmp_path):
    """core.log_scale mirrors DelphiRF's adaptive_log1p_scale() and add_log_transformed()."""
    prepared = scaled_triangle()
    cutoff = pd.Timestamp("2024-01-06")
    path = tmp_path / "triangle.csv"
    prepared.assign(reference_date=prepared.reference_date.dt.date,
                    report_date=prepared.report_date.dt.date,
                    target_date=prepared.target_date.dt.date,
                    # As R writes the triangle.
                    genuine_event=prepared.genuine_event.map({True: "TRUE", False: "FALSE"}),
                    ).to_csv(path, index=False)
    script = f"""
      suppressMessages(library(DelphiRF))
      df <- utils::read.csv("{path}")
      df$report_date <- as.Date(df$report_date)
      out <- do.call(rbind, lapply(split(df, df$geo_value), function(g) {{
        log1p_scale_at_origin(NULL, as.Date("{cutoff.date()}"), list(g))$frames[[1]]
      }}))
      out <- out[order(out$geo_value, out$reference_date, out$lag), ]
      cat(jsonlite::toJSON(list(
        log1p_scale = out$log1p_scale, log_value_raw = out$log_value_raw,
        log_value_target_7dav = out$log_value_target_7dav,
        log_delta = out$log_delta_value_7dav_lag7), digits = NA))
    """
    result = subprocess.run([shutil.which("Rscript"), "-e", script], capture_output=True,
                            text=True, check=True)
    delphirf = json.loads(result.stdout)
    scales = scales_at_cutoff(prepared, cutoff)
    python = rescale(prepared, prepared.geo_value.map(scales).to_numpy(float)).sort_values(
        ["geo_value", "reference_date", "lag"])
    np.testing.assert_allclose(python.log1p_scale, delphirf["log1p_scale"], rtol=1e-12)
    np.testing.assert_allclose(python.log_value_raw, delphirf["log_value_raw"], rtol=1e-12)
    np.testing.assert_allclose(python.log_value_target_7dav, delphirf["log_value_target_7dav"],
                               rtol=1e-12)
    np.testing.assert_allclose(python.log_delta_value_7dav_lag7, delphirf["log_delta"],
                               rtol=1e-12)


# --- configuration ---------------------------------------------------------

def test_the_raw_config_reads_preprocessing_log1p_scale(tmp_path):
    import argparse

    from autodelphirf.app import cli

    path = tmp_path / "raw.json"
    base = {"name": "x", "archive": "a.csv"}
    path.write_text(json.dumps({**base, "preprocessing": {"log1p_scale": None}}))
    assert cli._load_raw_config(argparse.Namespace(raw_config=str(path))).log1p_scale is None
    path.write_text(json.dumps({**base, "preprocessing": {"log1p_scale": 0.5}}))
    assert cli._load_raw_config(argparse.Namespace(raw_config=str(path))).log1p_scale == 0.5


def test_the_r_training_call_fixes_the_scale_only_when_preparation_did(tmp_path, monkeypatch):
    from autodelphirf.models.delphirf_backend import train_delphirf

    def command(log1p_scale):
        prepared_dir = tmp_path / "prepared"
        prepared_dir.mkdir(exist_ok=True)
        raw = tmp_path / "raw.csv"
        raw.write_text("reference_date,report_date,value,geo_value\n")
        resolved = {"reference_col": "reference_date", "report_col": "report_date",
                    "value_cols": ["value"], "value_type": "count", "lag_terms": [1, 7],
                    "weekday_groups": {}, "log1p_scale": log1p_scale}
        (prepared_dir / "preparation.json").write_text(json.dumps(
            {"raw_archive": str(raw), "resolved_preprocessing": resolved}))
        (prepared_dir / "test_dates.csv").write_text("test_date\n")
        captured = {}
        monkeypatch.setattr("autodelphirf.models.delphirf_backend.rscript_executable",
                            lambda: "Rscript")
        monkeypatch.setattr("autodelphirf.models.delphirf_backend.subprocess.run",
                            lambda command, **_: captured.update(command=command)
                            or SimpleNamespace(returncode=0))
        config = SimpleNamespace(prepared_dir=prepared_dir, schedule_file="test_dates.csv",
                                 genuine_training=True, genuine_testing=True)
        train_delphirf(config, pd.DataFrame(), pd.DataFrame(), {"delphirf": "RevRoute DelphiRF"},
                       tmp_path / "predictions.csv.gz")
        return captured["command"]

    assert "--log1p-scale" not in command(None)          # adaptive, set per cutoff in R
    fixed = command(0.5)
    assert fixed[fixed.index("--log1p-scale") + 1] == "0.5"


def test_preparation_validates_and_records_log1p_scale():
    from autodelphirf.pre_diagnosis import preparation

    assert "log1p_scale" in preparation.PreparationSpec.__dataclass_fields__
    assert preparation.PreparationSpec.__dataclass_fields__["log1p_scale"].default is None
    with pytest.raises(preparation.PreparationError, match="log1p_scale must be a positive"):
        preparation.build_spec("x", "missing.csv", "out", value_cols=["value"], log1p_scale=0)


def test_preparation_validates_and_records_upper_bound():
    from autodelphirf.pre_diagnosis import preparation

    field = preparation.PreparationSpec.__dataclass_fields__["upper_bound"]
    assert field.default is None
    for bad in (0, -1, True, "100", float("nan"), float("inf")):
        with pytest.raises(preparation.PreparationError, match="upper_bound must be a positive"):
            preparation.build_spec("x", "missing.csv", "out", value_cols=["value"], upper_bound=bad)


def test_the_raw_config_reads_preprocessing_upper_bound(tmp_path):
    import argparse

    from autodelphirf.app import cli

    path = tmp_path / "raw.json"
    base = {"name": "x", "archive": "a.csv"}
    path.write_text(json.dumps({**base, "preprocessing": {"upper_bound": 100}}))
    assert cli._load_raw_config(argparse.Namespace(raw_config=str(path))).upper_bound == 100
    path.write_text(json.dumps(base))
    assert cli._load_raw_config(argparse.Namespace(raw_config=str(path))).upper_bound is None


# --- one value column, as given; end to end ---------------------------------

def _run(tmp_path, name, frame, *extra):
    from autodelphirf.app import cli
    from autodelphirf.core.io import read_csv
    archive = tmp_path / f"{name}.csv"
    frame.to_csv(archive, index=False)
    work = tmp_path / name
    assert cli.main(["run", "--archive", str(archive), "--name", name, "--out", str(work),
                     "--target-lag", "21", "--triangle-format", "csv", *extra]) == 0
    predictions = read_csv(work / "results" / "predictions.csv.gz")
    return predictions[predictions.method.eq("delphirf")].reset_index(drop=True), work


@requires_delphirf
def test_a_percentage_series_is_preserved_and_forecast_above_one(tmp_path):
    from conftest import archive_frame
    from autodelphirf.core.io import load_prepared_triangles
    frame = archive_frame(days=220, max_lag=45, halflife=8.0)
    frame["value"] = frame["value"] / 50            # an NSSP-like percentage, about 1 to 4.4
    model, work = _run(tmp_path, "pct", frame, "--value-type", "fraction")
    triangle = load_prepared_triangles(work / "pct")
    # Preparation keeps the values as given: nothing is rescaled or clamped to [0, 1].
    assert triangle.value_raw.max() > 4 and triangle.upper_bound.isna().all()
    scored = model[model.prediction_working.notna() & model.truth.notna()]
    assert len(scored) and scored.truth.max() > 1 and scored.prediction.max() > 1
    assert np.allclose(scored.prediction,
                       np.maximum(scored.log1p_scale * np.expm1(scored.prediction_working), 0))
    assert np.allclose(scored.truth, scored.log1p_scale * np.expm1(scored.truth_working))


@requires_delphirf
def test_an_upper_bound_caps_every_quantile_of_a_percentage(tmp_path):
    from conftest import archive_frame
    from autodelphirf.core.io import load_prepared_triangles
    frame = archive_frame(days=220, max_lag=45, halflife=8.0)
    frame["value"] = frame["value"] / 50            # about 1 to 4.4
    model, work = _run(tmp_path, "pct_bound", frame, "--value-type", "fraction",
                       "--upper-bound", "3")
    assert (load_prepared_triangles(work / "pct_bound").upper_bound == 3).all()
    forecast = model[model.prediction_working.notna()]
    q = [f"q{tau:g}" for tau in QUANTILE_TAUS]
    values = forecast[["prediction", *q]].to_numpy(float)
    assert np.nanmax(values) == 3 and (values[np.isfinite(values)] <= 3).all()
    # Clipping only: below the bound, the same a * expm1(working) as without one.
    below = forecast.prediction < 3
    assert np.allclose(forecast.prediction[below],
                       forecast.log1p_scale[below] * np.expm1(forecast.prediction_working[below]))


@requires_delphirf
def test_the_adaptive_scale_is_invariant_to_the_unit_of_measurement(tmp_path):
    """The same series in two units gives the same working-scale fit and proportional forecasts.

    Equal up to numerical precision: the triangle is written to CSV at 15 significant digits, where
    x and 64 x round differently, and the interior-point solver turns that into differences near its
    own tolerance (about 1e-7 relative).
    """
    from conftest import archive_frame
    frame = archive_frame(days=220, max_lag=45, halflife=8.0)
    scaled = frame.assign(value=frame.value * 64)   # a power of two: exact in floating point
    small, _ = _run(tmp_path, "unit1", frame)
    large, _ = _run(tmp_path, "unit64", scaled)
    keys = ["fold", "geo_value", "reference_date", "report_date", "lag"]
    joined = small.merge(large, on=keys, suffixes=("", "_64"))
    assert len(joined) == len(small) == len(large) > 0
    np.testing.assert_allclose(joined.log1p_scale_64, 64 * joined.log1p_scale, rtol=1e-12)
    np.testing.assert_allclose(joined.prediction_working_64, joined.prediction_working,
                               rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(joined.prediction_64, 64 * joined.prediction, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(joined.wis_reporting_64, 64 * joined.wis_reporting,
                               rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(joined["q0.9_working_64"], joined["q0.9_working"], rtol=1e-5, atol=1e-9)


@requires_delphirf
def test_a_two_column_fraction_is_built_bounded_and_inverted(tmp_path):
    from conftest import archive_frame
    from autodelphirf.core.io import load_prepared_triangles
    frame = archive_frame(days=220, max_lag=45, halflife=8.0)
    frame["numerator"] = (frame.value / 10).round()
    frame["denominator"] = (frame.value * 3).round()
    model, work = _run(tmp_path, "frac", frame.drop(columns="value"), "--value-type", "fraction",
                       "--value-col", "numerator", "--value-col", "denominator")
    triangle = load_prepared_triangles(work / "frac")
    numerator, denominator = triangle.value_raw_num, triangle.value_raw_denom
    assert np.allclose(triangle.value_raw, numerator / np.maximum(np.maximum(denominator, numerator), 1))
    assert (triangle.upper_bound == 1).all()
    available = model[model.prediction_working.notna()]
    quantiles = available.filter(regex=r"^q[0-9.]+$").to_numpy()
    assert len(available) and np.nanmin(quantiles) >= 0 and np.nanmax(quantiles) <= 1
    assert np.allclose(available.prediction, np.clip(
        available.log1p_scale * np.expm1(available.prediction_working), 0, 1))
