"""County mode: automatic for large daily datasets, and the same results as without it."""
import json
from dataclasses import replace

import pandas as pd
import pytest

from autodelphirf.app import cli
from autodelphirf.core import county_mode
from autodelphirf.core.config import load_dataset_config
from autodelphirf.revroute.pooling.compact import settings
from autodelphirf.workflow.pipeline import run_pipeline

from test_skipped_and_duplicates import archive_frame


@pytest.mark.parametrize("requested, locations, resolution, expected", [
    ("auto", 501, "daily", True), ("auto", 500, "daily", False), ("auto", 2507, "weekly", False),
    ("auto", 50, "daily", False), ("on", 5, "weekly", True), ("off", 3000, "daily", False),
])
def test_county_mode_turns_on_for_many_daily_locations(requested, locations, resolution, expected):
    assert county_mode.resolve_county_mode(requested, locations, resolution) is expected


def test_county_mode_rejects_unknown_values():
    with pytest.raises(ValueError, match="county_mode"):
        county_mode.check_county_mode("sometimes")


def test_county_mode_settings_apply_only_inside_a_run(tmp_path, monkeypatch):
    for name in ("AUTODELPHIRF_STAGE1_LINKAGE", "AUTODELPHIRF_STAGE2_PRUNE", "AUTODELPHIRF_STAGE2_STATE_DIR"):
        monkeypatch.delenv(name, raising=False)
    assert (settings.stage1_linkage(), settings.stage2_prune(), settings.stage2_state_dir()) == ("pairs", False, None)
    with county_mode.active(tmp_path / "states"):
        assert settings.stage1_linkage() == "best_candidate" and settings.stage2_prune()
        assert settings.stage2_state_dir() == str(tmp_path / "states")
        assert county_mode.setting("pool_backend") == "compact_exact"
    assert (settings.stage1_linkage(), settings.stage2_prune(), settings.stage2_state_dir()) == ("pairs", False, None)
    assert county_mode.setting("pool_backend") is None


def test_county_mode_gives_the_same_results(tmp_path):
    archive = tmp_path / "archive.csv"
    archive_frame(days=300, max_lag=60, halflife=9.0, locations=("aa", "bb", "cc")).to_csv(archive, index=False)
    work = tmp_path / "off"
    assert cli.main(["run", "--archive", str(archive), "--name", "county", "--out", str(work),
                     "--target-lag", "21", "--methods", "baseline_null,delphirf"]) == 0
    off = work / "results"
    manifest = json.loads((off / "run_manifest.json").read_text())
    assert manifest["county_mode"] == {"setting": "auto", "active": False, "locations": 3,
                                       "temporal_resolution": "daily"}
    config = load_dataset_config(work / "county.json")
    on = tmp_path / "on" / "results"
    # The whole-triangle county path (the chunked backtest, its default, is tested in test_county_backtest).
    run_pipeline(replace(config, output_dir=on, county_mode="on", chunked_backtest=False))
    manifest = json.loads((on / "run_manifest.json").read_text())
    assert manifest["county_mode"]["active"] is True
    assert not (on / "stage2_states").exists()
    keys = ["method", "fold", "geo_value", "reference_date", "report_date", "lag"]
    a = pd.read_csv(off / "predictions.csv.gz").sort_values(keys).reset_index(drop=True)
    b = pd.read_csv(on / "predictions.csv.gz").sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    for name in ("revroute_pools_by_quantile.csv", "revroute_pools.csv", "revroute_pool_summary.csv"):
        if (off / name).exists():
            assert (off / name).read_bytes() == (on / name).read_bytes(), name


def test_batched_delphirf_fits_give_the_same_forecasts(tmp_path, monkeypatch):
    """County mode fits each origin's pools in batches that load only their tasks' rows; a tiny row
    budget forces many batches. Forecasts, pools and scores equal the one-process fit."""
    from autodelphirf.models import batched_fit
    archive = tmp_path / "archive.csv"
    archive_frame(days=300, max_lag=60, halflife=9.0, locations=("aa", "bb", "cc")).to_csv(archive, index=False)
    work = tmp_path / "plain"
    assert cli.main(["run", "--archive", str(archive), "--name", "county", "--out", str(work),
                     "--target-lag", "21", "--methods", "baseline_null,delphirf"]) == 0
    plain = work / "results"
    config = load_dataset_config(work / "county.json")
    runs = []
    real = batched_fit.fit_in_batches

    def recording(*args, **kwargs):
        stats = real(*args, **kwargs)
        runs.append(stats)
        return stats

    monkeypatch.setattr(batched_fit, "fit_in_batches", recording)
    monkeypatch.setattr(county_mode, "FIT_BATCH_ROWS", 1_500)
    batched = tmp_path / "batched" / "results"
    run_pipeline(replace(config, output_dir=batched, county_mode="on", chunked_backtest=False))
    assert runs and max(r["batches"] for r in runs) > 2
    keys = ["method", "fold", "geo_value", "reference_date", "report_date", "lag"]
    a = pd.read_csv(plain / "predictions.csv.gz").sort_values(keys).reset_index(drop=True)
    b = pd.read_csv(batched / "predictions.csv.gz").sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    for name in ("revroute_pools_by_quantile.csv", "revroute_pool_summary.csv"):
        assert (plain / name).read_bytes() == (batched / name).read_bytes(), name
    # Each origin's batch inputs are temporary: removed once its forecasts are assembled.
    assert not list(batched.rglob("*.batches"))
