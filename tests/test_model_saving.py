"""Saving the fitted models is on by default; ``run --no-save-models`` keeps none, with the same forecasts."""
import json

import pandas as pd
import pytest

from autodelphirf.app import cli
from autodelphirf.core.config import load_dataset_config
from autodelphirf.workflow.pipeline import run_pipeline

from test_skipped_and_duplicates import archive_frame


def _run(tmp_path, name, *extra):
    frame = archive_frame(days=300, max_lag=60, halflife=9.0, locations=("aa", "bb"))
    archive = tmp_path / "archive.csv"
    if not archive.exists():
        frame.to_csv(archive, index=False)
    work = tmp_path / name
    assert cli.main(["run", "--archive", str(archive), "--name", "save", "--out", str(work),
                     "--target-lag", "21", "--methods", "baseline_null,delphirf", *extra]) == 0
    return work / "results"


def test_models_are_saved_by_default_and_optional(tmp_path):
    saved = _run(tmp_path, "saved")
    unsaved = _run(tmp_path, "unsaved", "--no-save-models")

    assert any((saved / "models").rglob("*.rds"))
    assert (saved / "model_manifest.json").is_file()
    assert json.loads((saved / "run_manifest.json").read_text())["models_saved"] is True

    assert not (unsaved / "models").exists()
    assert not (unsaved / "model_manifest.json").exists()
    assert not (unsaved / "deployment_state.json").exists()
    manifest = json.loads((unsaved / "run_manifest.json").read_text())
    assert manifest["models_saved"] is False
    assert manifest["delphirf_provenance"]["models_saved"] is False

    keys = ["method", "fold", "geo_value", "reference_date", "report_date", "lag"]
    a = pd.read_csv(saved / "predictions.csv.gz").sort_values(keys).reset_index(drop=True)
    b = pd.read_csv(unsaved / "predictions.csv.gz").sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_an_update_needs_saved_models(tmp_path):
    with pytest.raises(ValueError, match="save_models=False"):
        run_pipeline(None, incremental_update=True, save_models=False)
    with pytest.raises(ValueError, match="save_models=False"):
        run_pipeline(None, model_mode="auto", save_models=False)
