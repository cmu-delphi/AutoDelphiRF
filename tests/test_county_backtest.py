"""The chunked backtest (`autodelphirf run`'s default in county mode) gives the whole-triangle results."""
import json
from dataclasses import replace

import pandas as pd
import pytest

from autodelphirf.app import cli
from autodelphirf.core.config import load_dataset_config
from autodelphirf.workflow import county_backtest
from autodelphirf.workflow.county_backtest import run_county_backtest
from autodelphirf.workflow.pipeline import run_pipeline

from test_skipped_and_duplicates import archive_frame


def _run_order(chunks, methods):
    """The chunk files' rows in `run`'s predictions order: method, origin, then location file order."""
    frames = []
    for index, path in enumerate(chunks):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame["_chunk"], frame["_row"] = index, range(len(frame))
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame["_method"] = frame["method"].map({method: i for i, method in enumerate(methods)})
    frame["_fold"] = frame["fold"].astype(int)
    frame = frame.sort_values(["_method", "_fold", "_chunk", "_row"], kind="stable")
    return frame.drop(columns=["_chunk", "_row", "_method", "_fold"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("county_backtest")
    archive = tmp_path / "archive.csv"
    archive_frame(days=300, max_lag=60, halflife=9.0,
                  locations=("aa", "bb", "cc", "dd", "ee")).to_csv(archive, index=False)
    work = tmp_path / "prepare"
    assert cli.main(["prepare", "--archive", str(archive), "--name", "county", "--out", str(work),
                     "--target-lag", "21", "--methods", "baseline_null,delphirf"]) == 0
    config = load_dataset_config(work / "county.json")
    reference = tmp_path / "run"
    run_pipeline(replace(config, output_dir=reference, county_mode="on", chunked_backtest=False))
    backtest = tmp_path / "backtest"
    # Small blocks: each origin's predictions are split by location chunk over several blocks.
    block_rows, county_backtest.PREDICTION_BLOCK_ROWS = county_backtest.PREDICTION_BLOCK_ROWS, 997
    # One location per chunk: every assembled table crosses chunk boundaries.
    first = run_county_backtest(replace(config, output_dir=backtest), last_origin=2, assess=False,
                                workers=2, pool_chunk_locations=2, assess_chunk_locations=1)
    # Origin 2 interrupted after its pooling, before its fits: the rerun fits it from its learned pools.
    by_origin = backtest / "_delphirf_predictions.csv.gz.by_origin"
    (by_origin / "origin_002.done.json").unlink()
    (by_origin / "origin_002.csv.gz").unlink()
    manifest = run_county_backtest(replace(config, output_dir=backtest), workers=2,
                                   pool_chunk_locations=2, assess_chunk_locations=1)
    county_backtest.PREDICTION_BLOCK_ROWS = block_rows
    # `run` in county mode takes the chunked backtest by default (default chunk sizes).
    default = tmp_path / "default"
    run_pipeline(replace(config, output_dir=default, county_mode="on"), save_models=False)
    return reference, backtest, config, first, manifest, default


def test_origins_resume_and_finish(runs):
    reference, backtest, config, first, manifest, _ = runs
    total = len(pd.read_csv(config.prepared_dir / config.schedule_file))
    assert first["origins_finished"] == [1, 2] and first["post_assessment"] is False
    assert manifest["origins_finished"] == list(range(1, total + 1))
    assert not (backtest / "county_work" / "slices").exists() or not any(
        (backtest / "county_work" / "slices").iterdir())


def test_pools_and_delphirf_predictions_are_the_same(runs):
    reference, backtest, *_ = runs
    for name in ("revroute_pools_by_quantile.csv", "revroute_pools.csv", "revroute_pool_summary.csv"):
        assert (reference / name).is_file() == (backtest / name).is_file(), name
        if (reference / name).is_file():
            assert (reference / name).read_bytes() == (backtest / name).read_bytes(), name
    by_origin = "_delphirf_predictions.csv.gz.by_origin"
    parts = sorted((reference / by_origin).glob("origin_*.csv.gz"))
    assert parts
    for part in parts:
        a = pd.read_csv(part, dtype=str, keep_default_na=False)
        b = pd.read_csv(backtest / by_origin / part.name, dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(a, b)


def test_predictions_and_scores_are_the_same(runs):
    reference, backtest, config, _, manifest, _ = runs
    expected = pd.read_csv(reference / "predictions.csv.gz", dtype=str, keep_default_na=False)
    chunks = sorted((backtest / "predictions_by_location").glob("chunk_*.csv.gz"))
    assert len(chunks) == 5
    got = _run_order(chunks, list(dict.fromkeys(expected["method"])))
    pd.testing.assert_frame_equal(expected, got)
    assert manifest["cases"] == json.loads((reference / "run_manifest.json").read_text())["cases"]


@pytest.mark.parametrize("name", [
    "bootstrap_pairwise_comparisons.csv", "web_tables/web_metrics_by_lag.csv",
    "web_tables/web_metrics_by_origin_lag.csv", "web_tables/web_metrics_by_location.csv",
    "diagnostics/summary.json", "diagnostics/missingness.csv", "target_lag_resolution.json",
    "_delphirf_predictions.csv.gz.fit_failures.csv", "_delphirf_predictions.csv.gz.dropped_test_rows.csv"])
def test_assessment_tables_are_the_same(runs, name):
    reference, backtest, *_ = runs
    assert (reference / name).is_file() == (backtest / name).is_file(), name
    if (reference / name).is_file():
        assert (reference / name).read_bytes() == (backtest / name).read_bytes(), name


def test_origins_must_run_in_order(runs, tmp_path):
    _, _, config, _, _, _ = runs
    with pytest.raises(ValueError, match="needs origins"):
        run_county_backtest(replace(config, output_dir=tmp_path / "out"), first_origin=2, last_origin=2,
                            assess=False, workers=1)


def test_run_takes_the_chunked_backtest_in_county_mode(runs):
    reference, _, _, _, _, default = runs
    manifest = json.loads((default / "run_manifest.json").read_text())
    assert manifest["chunked_backtest"] is True and not (default / "predictions.csv.gz").exists()
    expected = pd.read_csv(reference / "predictions.csv.gz", dtype=str, keep_default_na=False)
    got = _run_order(sorted((default / "predictions_by_location").glob("chunk_*.csv.gz")),
                     list(dict.fromkeys(expected["method"])))
    pd.testing.assert_frame_equal(expected, got)
    for name in ("revroute_pools_by_quantile.csv", "revroute_pool_summary.csv",
                 "bootstrap_pairwise_comparisons.csv", "web_tables/web_metrics_by_lag.csv"):
        assert (reference / name).read_bytes() == (default / name).read_bytes(), name


def test_chunked_backtest_choice(runs):
    _, _, config, *_ = runs
    on = replace(config, county_mode="on")
    assert county_backtest.chunked_backtest_choice(on) == (True, [])
    assert county_backtest.chunked_backtest_choice(replace(on, chunked_backtest=False)) == (False, [])
    assert county_backtest.chunked_backtest_choice(replace(config, county_mode="off")) == (False, [])
    assert county_backtest.chunked_backtest_choice(on, incremental_update=True) == (False, [])
    use, reasons = county_backtest.chunked_backtest_choice(on, calibration=True)
    assert not use and "calibration" in reasons[0]
    use, reasons = county_backtest.chunked_backtest_choice(
        replace(on, model_methods=tuple(on.model_methods) + ("naive_delphirf",)))
    assert not use and "RevRoute DelphiRF only" in reasons[0]


def test_a_rerun_with_other_settings_starts_over(runs, tmp_path, capsys):
    _, backtest, config, *_ = runs
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(backtest, copy)
    work = copy / "county_work"
    key = json.loads((work / county_backtest.RUN_KEY_FILE).read_text())["key"]
    county_backtest._reset_if_stale(copy, work, key)          # same inputs: everything kept
    assert (copy / "_delphirf_predictions.csv.gz.by_origin" / "origin_001.done.json").is_file()
    county_backtest._reset_if_stale(copy, work, "other")       # other inputs: this run's state removed
    assert "starting the backtest over" in capsys.readouterr().out
    assert not (copy / "_delphirf_predictions.csv.gz.by_origin").exists()
    assert not (copy / "revroute_pool_summary.csv").exists()
    assert json.loads((work / county_backtest.RUN_KEY_FILE).read_text())["key"] == "other"
