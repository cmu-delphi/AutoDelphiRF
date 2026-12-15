from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autodelphirf.post_assessment.run import (assess_results,
                                              save_assessment_outputs, sha256)
from autodelphirf.post_assessment.web_metrics import (_early_lag_location_summary,
                                                      _location_quantile_summary,
                                                      combine_web_metric_parts, web_metric_parts)
from autodelphirf.core.config import load_dataset_config, write_resolved_config
from autodelphirf.workflow.assessment_pipeline import (forecast_time_assessment,
                                                       run_reliability_and_calibration)
from autodelphirf.workflow.case_construction import genuine_event_rows as _genuine_event_rows


def test_web_score_bands_weight_locations_equally_after_within_location_averaging():
    scored = pd.DataFrame({
        "lag": [1, 1, 1, 1],
        "method": ["delphirf"] * 4,
        "geo_value": ["a", "a", "b", "b"],
        "absolute_error": [1.0, 3.0, 10.0, 14.0],
        "wis_reporting": [2.0, 4.0, 20.0, 24.0],
        "relative_error_pct": [5.0, 7.0, 20.0, 24.0],
        "relative_wis_pct": [6.0, 8.0, 22.0, 26.0],
    })
    summary = _location_quantile_summary(scored, ["lag", "method"])
    ae = summary[summary.metric.eq("ae")].iloc[0]
    wis = summary[summary.metric.eq("wis")].iloc[0]
    assert ae.n_locations == 2
    assert ae["median"] == pytest.approx(7.0)  # median of location means 2 and 12
    assert ae.q10 == pytest.approx(3.0)
    assert ae.q90 == pytest.approx(11.0)
    assert wis["median"] == pytest.approx(12.5)
    assert set(summary.metric) == {"ae", "wis", "ae_pct", "wis_pct"}


def test_early_lag_location_summary_reports_mean_and_sample_sd_through_day_14():
    scored = pd.DataFrame({
        "lag": [1, 14, 15, 1, 14],
        "method": ["delphirf"] * 5,
        "geo_value": ["a", "a", "a", "b", "b"],
        "absolute_error": [1.0, 3.0, 100.0, 4.0, 8.0],
        "wis_reporting": [2.0, 6.0, 200.0, float("nan"), float("nan")],
        "relative_error_pct": [5.0, 7.0, 100.0, 8.0, 12.0],
        "relative_wis_pct": [6.0, 10.0, 200.0, float("nan"), float("nan")],
    })

    summary = _early_lag_location_summary(scored)
    a_ae = summary[(summary.geo_value == "a") & (summary.metric == "ae")].iloc[0]
    b_ae = summary[(summary.geo_value == "b") & (summary.metric == "ae")].iloc[0]

    assert a_ae["mean"] == pytest.approx(2.0)
    assert a_ae["std"] == pytest.approx(2 ** 0.5)
    assert a_ae.n == 2 and a_ae.maximum_lag == 14
    assert b_ae["mean"] == pytest.approx(6.0)
    assert set(summary[summary.metric.eq("wis")].geo_value) == {"a"}
    assert set(summary.metric) == {"ae", "wis", "ae_pct", "wis_pct"}



def _interleaved_scores(seed, locations=6, rows=4000):
    """Scored rows of several locations, interleaved, every case scored by both methods."""
    rng = np.random.default_rng(seed)
    cases = pd.DataFrame({"geo_value": rng.choice([f"{g:05d}" for g in range(locations)], rows),
                          "fold": rng.integers(1, 4, rows),
                          "reference_date": pd.Timestamp("2021-01-01")
                          + pd.to_timedelta(np.arange(rows) // 30, unit="D"),
                          "lag": np.arange(rows) % 30})
    cases["report_date"] = cases.reference_date + pd.to_timedelta(cases.lag, unit="D")
    cases["cutoff"] = pd.Timestamp("2021-01-01") + pd.to_timedelta(cases.fold * 7, unit="D")
    frames = []
    for method in ("baseline_null", "delphirf"):
        frame = cases.assign(method=method, model_available=True)
        for column in ("absolute_error", "wis_reporting", "relative_error_pct", "relative_wis_pct"):
            frame[column] = rng.exponential(1.0, rows) * 10.0 ** rng.uniform(-3, 3, rows)
        frame.loc[rng.random(rows) < 0.1, "wis_reporting"] = np.nan
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("chunk", [1, 2, 4])
def test_web_tables_from_location_chunks_equal_the_whole_data_tables(seed, chunk):
    """The chunked backtest assembles the web tables from location chunks: bit for bit the tables of the
    whole data (pandas' grouped mean alone is not; it depends on the other groups in the frame)."""
    scored = _interleaved_scores(seed)
    whole = combine_web_metric_parts([web_metric_parts(scored)])
    geos = sorted(scored.geo_value.unique())
    chunked = combine_web_metric_parts([web_metric_parts(scored[scored.geo_value.isin(geos[i:i + chunk])])
                                        for i in range(0, len(geos), chunk)])
    for name, table in whole.items():
        assert len(table)
        assert chunked[name].to_csv(index=False) == table.to_csv(index=False), name


def config_payload(tmp_path, results):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    return {
        "name": "example",
        "prepared_dir": str(prepared),
        "output_dir": str(results),
        "working_scale": "log_value",
        "model_methods": ["baseline_null", "delphirf"],
        "model_methods": ["baseline_null", "delphirf"],
        "comparator_methods": {"delphirf": "RevRoute DelphiRF"},
        "comparator_quantile_template": "q{tau:g}",
        "calibration_assessment": True,
    }


def write_restart_bundle(tmp_path):
    """Create the complete, model-free side of the forecast/assessment boundary."""
    results = tmp_path / "results"
    results.mkdir()
    source = tmp_path / "source.json"
    source.write_text(json.dumps(config_payload(tmp_path, results)))
    config = load_dataset_config(source)
    write_resolved_config(config, results / "resolved_config.json")
    frame = pd.DataFrame({
        "fold": [1], "cutoff": ["2024-01-01"], "geo_value": ["aa"],
        "reference_date": ["2023-12-31"], "report_date": ["2024-01-01"],
        "target_date": ["2024-01-28"], "lag": [1], "genuine_event": [True],
    })
    frame.to_csv(results / "predictions.csv.gz", index=False, compression="gzip")
    return results, config


def test_resolved_config_round_trips_every_assessment_setting(tmp_path):
    source = tmp_path / "source.json"
    results = tmp_path / "results"
    source.write_text(json.dumps(config_payload(tmp_path, results)))
    original = load_dataset_config(source)
    snapshot = write_resolved_config(original, results / "resolved_config.json")
    loaded = load_dataset_config(snapshot)
    assert loaded == original
    raw = json.loads(snapshot.read_text())
    assert raw["working_scale"] == "log_value"
    assert raw["comparator_quantile_template"] == "q{tau:g}"


def test_assessment_restarts_from_predictions_without_model_fitting(tmp_path, monkeypatch):
    results, _ = write_restart_bundle(tmp_path)
    empty = pd.DataFrame()
    called = {}

    def fake_assessment(long, config, pool_assignments=None, mode="full"):
        called["rows"] = len(long)
        called["mode"] = mode
        called["pool_assignments"] = pool_assignments
        called["date_types"] = (long.cutoff.dtype, long.reference_date.dtype)
        return {"calibration": empty, "interval_calibration": empty,
                "bootstrap": empty}

    monkeypatch.setattr("autodelphirf.post_assessment.run.run_reliability_and_calibration", fake_assessment)
    output = assess_results(results, tmp_path / "assessment", assessment_mode="full")
    assert called["rows"] == 1
    assert called["mode"] == "full"
    assert called["pool_assignments"] is None
    assert all(str(dtype).startswith("datetime64") for dtype in called["date_types"])
    manifest = json.loads((output / "assessment_manifest.json").read_text())
    assert manifest["model_fitting_performed"] is False
    assert set(manifest["inputs"]) == {"predictions.csv.gz", "resolved_config.json"}
    for name, record in manifest["inputs"].items():
        assert record["sha256"] == sha256(results / name)
        assert record["bytes"] == (results / name).stat().st_size
    assert (output / "bootstrap_pairwise_comparisons.csv").is_file()
    assert not (output / "report").exists()
    with pytest.raises(FileExistsError, match="not empty"):
        assess_results(results, output, assessment_mode="full")


def test_default_reassessment_uses_issued_ledger_and_grades_after_truth_matures(tmp_path):
    results, _ = write_restart_bundle(tmp_path)
    forecasts = pd.DataFrame({
        "method": ["delphirf", "delphirf"], "geo_value": ["aa", "aa"],
        "reference_date": ["2023-12-31"] * 2,
        "report_date": ["2024-01-01", "2024-01-02"],
        "target_date": ["2024-01-28"] * 2,
        "genuine_event": [True, True], "model_available": [True, True],
        "truth": [float("nan"), float("nan")],
    })
    for tau in (.01, .025, .1, .25, .5, .75, .9, .975, .99):
        forecasts[f"q{tau:g}_working"] = [10 * (tau - .5), 5 + 10 * (tau - .5)]
        forecasts[f"q{tau:g}"] = forecasts[f"q{tau:g}_working"]
    forecasts.to_csv(results / "forecast_ledger.csv.gz", index=False, compression="gzip")

    output = assess_results(results, tmp_path / "before")
    decisions = pd.read_csv(output / "reassessment_decisions.csv.gz")
    assert len(decisions) == 1
    assert decisions.iloc[0].flag == 1
    assert pd.isna(decisions.iloc[0]["miss"])
    assert pd.read_csv(output / "reassessment_by_age.csv").empty
    manifest = json.loads((output / "assessment_manifest.json").read_text())
    assert manifest["assessment_mode"] == "reassessment"
    assert "forecast_ledger.csv.gz" in manifest["inputs"]

    forecasts["truth"] = 5.
    forecasts.to_csv(results / "forecast_ledger.csv.gz", index=False, compression="gzip")
    output = assess_results(results, tmp_path / "after")
    decisions = pd.read_csv(output / "reassessment_decisions.csv.gz")
    assert decisions.iloc[0]["miss"] == 1
    assert pd.read_csv(output / "reassessment_by_age.csv").iloc[0]["n"] == 1


def test_assessment_writes_optional_calibration_diagnostics(tmp_path):
    empty = pd.DataFrame()
    outputs = {
        "calibration": empty, "interval_calibration": empty,
        "bootstrap": empty,
        "calibration_variants": pd.DataFrame({"calibration_strategy": ["quantile_map_pool"]}),
        "calibration_comparison": pd.DataFrame({"strategy": ["endpoint"]}),
        "quantile_reliability": pd.DataFrame({"strategy": ["base"]}),
        "pit_diagnostics": pd.DataFrame({"pit_lower": [.1], "pit_upper": [.25]}),
    }
    save_assessment_outputs(outputs, tmp_path)
    assert {"calibration_variants.csv.gz", "calibration_strategy_comparison.csv",
            "quantile_reliability.csv", "pit_diagnostics.csv.gz"} <= {
                path.name for path in tmp_path.iterdir()}


def test_pit_only_writes_diagnostics_without_recalibration_files(tmp_path):
    empty = pd.DataFrame()
    outputs = {
        "calibration": empty, "interval_calibration": empty,
        "bootstrap": empty,
        "calibration_variants": empty, "calibration_comparison": empty,
        "quantile_reliability": pd.DataFrame({"strategy": ["base"]}),
        "pit_diagnostics": pd.DataFrame({"strategy": ["base"]}),
    }

    save_assessment_outputs(outputs, tmp_path, mode="pit")

    names = {path.name for path in tmp_path.iterdir()}
    assert names == {"quantile_reliability.csv", "pit_diagnostics.csv.gz"}


def test_recalibration_only_writes_exact_recalibration_file_set(tmp_path):
    empty = pd.DataFrame()
    outputs = {
        "calibration": empty, "interval_calibration": empty,
        "bootstrap": empty,
        "calibration_variants": empty, "calibration_comparison": empty,
        "quantile_reliability": empty, "pit_diagnostics": empty,
    }

    save_assessment_outputs(outputs, tmp_path, mode="recalibration")

    assert {path.name for path in tmp_path.iterdir()} == {
        "calibration.csv.gz", "interval_calibration.csv",
        "calibration_variants.csv.gz", "calibration_strategy_comparison.csv",
        "quantile_reliability.csv", "pit_diagnostics.csv.gz",
    }


def test_recalibration_only_runs_from_frozen_predictions_without_a_report(tmp_path):
    results, _ = write_restart_bundle(tmp_path)
    frame = pd.read_csv(results / "predictions.csv.gz")
    frame["method"] = "delphirf"
    frame["truth"] = 1.
    frame["wis_reporting"] = 0.
    for tau in (.01, .025, .1, .25, .5, .75, .9, .975, .99):
        frame[f"q{tau:g}"] = tau
    frame.to_csv(results / "predictions.csv.gz", index=False, compression="gzip")

    output = assess_results(
        results, tmp_path / "recalibration", assessment_mode="recalibration")

    names = {path.name for path in output.iterdir()}
    assert "calibration.csv.gz" in names
    assert "calibration_variants.csv.gz" in names
    assert "quantile_reliability.csv" in names
    assert "pit_diagnostics.csv.gz" in names
    assert "reliability.csv.gz" not in names
    assert "bootstrap_pairwise_comparisons.csv" not in names
    assert not (output / "report").exists()
    manifest = json.loads((output / "assessment_manifest.json").read_text())
    assert manifest["assessment_mode"] == "recalibration"


@pytest.mark.parametrize("mode", ["pit", "recalibration"])
def test_reliability_and_calibration_modes_return_only_their_outputs(monkeypatch, mode):
    row = pd.DataFrame({"method": ["delphirf"], "truth": [1.]})
    for tau in (.01, .025, .1, .25, .5, .75, .9, .975, .99):
        row[f"q{tau:g}"] = tau
        row[f"cal_q{tau:g}"] = tau
    row["cal_wis_reporting"] = 1.
    calibrated = row.assign(calibration_strategy="endpoint")
    variants = row.assign(calibration_strategy="quantile_map_location_lag")
    quantile_reliability = pd.DataFrame({"strategy": ["base"]})
    pit = pd.DataFrame({"strategy": ["base"]})
    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.prospective_calibration",
                        lambda *args, **kwargs: calibrated.copy())
    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.prospective_quantile_mapping",
                        lambda *args, **kwargs: variants.copy())
    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.pit_diagnostics",
                        lambda *args, **kwargs: (quantile_reliability, pit))
    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.LEVELS", (50,))
    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.add_interval_columns",
                        lambda frame, *args, **kwargs: frame.assign(
                            coverage_50=True, width_50=1., lower_miss_50=False,
                            upper_miss_50=False, wis_reporting=1., cal_wis_reporting=1.))
    config = SimpleNamespace(
        comparator_quantile_template=None, comparator_methods=[],
        model_methods=["delphirf"], calibration_assessment=True,
        working_scale="identity")

    outputs = run_reliability_and_calibration(row, config, mode=mode)

    assert not outputs["quantile_reliability"].empty
    assert not outputs["pit_diagnostics"].empty
    assert outputs["bootstrap"].empty
    if mode == "pit":
        assert outputs["calibration"].empty
        assert outputs["calibration_variants"].empty
        assert outputs["calibration_comparison"].empty
        assert outputs["interval_calibration"].empty
    else:
        assert not outputs["calibration"].empty
        assert not outputs["calibration_variants"].empty
        assert not outputs["calibration_comparison"].empty
        assert not outputs["interval_calibration"].empty


def test_assessment_defaults_to_genuine_events_and_can_include_all(tmp_path, monkeypatch):
    results, _ = write_restart_bundle(tmp_path)
    frame = pd.read_csv(results / "predictions.csv.gz")
    frame = pd.concat([frame.assign(genuine_event=True),
                       frame.assign(genuine_event=False, geo_value="bb")], ignore_index=True)
    frame.to_csv(results / "predictions.csv.gz", index=False, compression="gzip")
    seen = []
    empty = pd.DataFrame()

    def fake_assessment(long, config, **kwargs):
        seen.append((len(long), kwargs))
        return {"calibration": empty, "interval_calibration": empty,
                "bootstrap": empty,
                "calibration_variants": empty, "calibration_comparison": empty,
                "quantile_reliability": empty, "pit_diagnostics": empty}

    monkeypatch.setattr(
        "autodelphirf.post_assessment.run.run_reliability_and_calibration", fake_assessment)
    assess_results(results, tmp_path / "genuine", assessment_mode="pit")
    assess_results(results, tmp_path / "all", assessment_mode="pit", event_filter="all")
    assess_results(results, tmp_path / "carried", assessment_mode="pit",
                   event_filter="carried")

    assert seen[0][0] == 1
    assert seen[0][1]["mode"] == "pit"
    assert seen[1][0] == 2
    assert seen[2][0] == 1


def test_assessment_reads_only_long_predictions(tmp_path, monkeypatch):
    results, _ = write_restart_bundle(tmp_path)
    (results / "predictions_wide.csv.gz").write_bytes(b"not a gzip file")   # an old run's file is ignored
    empty = pd.DataFrame()
    monkeypatch.setattr(
        "autodelphirf.post_assessment.run.run_reliability_and_calibration",
        lambda *args, **kwargs: {
            "calibration": empty, "interval_calibration": empty,
            "bootstrap": empty,
            "calibration_variants": empty, "calibration_comparison": empty,
            "quantile_reliability": empty, "pit_diagnostics": empty})

    output = assess_results(results, tmp_path / "pit", assessment_mode="pit")

    manifest = json.loads((output / "assessment_manifest.json").read_text())
    assert set(manifest["inputs"]) == {"predictions.csv.gz", "resolved_config.json"}
    assert "wide" not in manifest["rows"]


def test_carried_filter_requires_event_provenance(tmp_path):
    results, _ = write_restart_bundle(tmp_path)
    path = results / "predictions.csv.gz"
    frame = pd.read_csv(path).drop(columns="genuine_event")
    frame.to_csv(path, index=False, compression="gzip")

    with pytest.raises(ValueError, match="requires a genuine_event column"):
        assess_results(results, tmp_path / "assessment", assessment_mode="pit",
                       event_filter="carried")


def test_carried_only_update_intentionally_has_no_calibrated_rows():
    carried = pd.DataFrame({"genuine_event": [False]})

    outputs = forecast_time_assessment(carried, carried, config=None)

    assert outputs["calibration"].empty
    assert outputs["calibration_variants"].empty
    assert outputs["pit_diagnostics"].empty


def test_forecast_time_assessment_filters_carried_rows_from_every_history_path(monkeypatch):
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    history = pd.DataFrame({
        "method": "delphirf", "cutoff": dates, "geo_value": ["a", "b", "c"],
        "reference_date": dates, "report_date": dates, "target_date": dates,
        "lag": 1, "genuine_event": [True, False, True],
    })
    newly_issued = history.iloc[1:].copy()
    seen = []

    def capture(frame, *args, **kwargs):
        seen.append(frame.copy())
        result = frame.copy()
        if "strategy" in kwargs:
            result["calibration_strategy"] = f"quantile_map_{kwargs['strategy']}"
        return result

    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.prospective_calibration", capture)
    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.prospective_quantile_mapping", capture)
    monkeypatch.setattr("autodelphirf.workflow.assessment_pipeline.pit_diagnostics",
                        lambda *args, **kwargs: (pd.DataFrame(), pd.DataFrame()))
    config = SimpleNamespace(
        comparator_quantile_template=None, comparator_methods=[],
        model_methods=["delphirf"], calibration_assessment=True,
        working_scale="identity")

    outputs = forecast_time_assessment(history, newly_issued, config)

    assert seen
    assert all(frame.genuine_event.all() for frame in seen)
    assert set(outputs["calibration"].geo_value) == {"c"}


def test_run_pipeline_and_forecast_assessment_share_the_genuine_event_filter():
    frame = pd.DataFrame({"genuine_event": [True, False, None], "value": [1, 2, 3]})

    filtered = _genuine_event_rows(frame)

    assert filtered.value.tolist() == [1]


def test_genuine_event_filter_rejects_missing_provenance():
    with pytest.raises(ValueError, match="requires a genuine_event column"):
        _genuine_event_rows(pd.DataFrame({"value": [1]}))


@pytest.mark.parametrize("missing", ["predictions.csv.gz", "resolved_config.json"])
def test_assessment_names_each_missing_required_input(tmp_path, missing):
    results, _ = write_restart_bundle(tmp_path)
    (results / missing).unlink()

    with pytest.raises(FileNotFoundError, match=missing):
        assess_results(results)
