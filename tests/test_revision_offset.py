"""delphirf_revision_offset: DelphiRF fits the remaining revision with the provisional value as an offset."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from autodelphirf.app import cli
from autodelphirf.core.config import load_dataset_config, write_resolved_config
from autodelphirf.models.delphirf_backend import train_delphirf


def test_the_setting_defaults_to_on_and_must_be_a_boolean(tmp_path):
    base = {"name": "x", "prepared_dir": "p", "output_dir": "o", "model_methods": ["delphirf"]}
    path = tmp_path / "d.json"
    path.write_text(json.dumps(base))
    assert load_dataset_config(path).delphirf_revision_offset is True
    path.write_text(json.dumps({**base, "delphirf_revision_offset": True}))
    config = load_dataset_config(path)
    assert config.delphirf_revision_offset is True
    resolved = json.loads(write_resolved_config(config, tmp_path / "r.json").read_text())
    assert resolved["delphirf_revision_offset"] is True
    path.write_text(json.dumps({**base, "delphirf_revision_offset": "yes"}))
    with pytest.raises(ValueError, match="delphirf_revision_offset"):
        load_dataset_config(path)


def _train_command(tmp_path, monkeypatch, **config_fields):
    prepared_dir = tmp_path / "prepared"
    prepared_dir.mkdir(exist_ok=True)
    raw = tmp_path / "raw.csv"
    raw.write_text("reference_date,report_date,value,geo_value\n")
    metadata = {"raw_archive": str(raw), "resolved_preprocessing": {
        "reference_col": "reference_date", "report_col": "report_date",
        "value_cols": ["value"], "value_type": "count", "lag_terms": [1, 7],
        "weekday_groups": {}}}
    (prepared_dir / "preparation.json").write_text(json.dumps(metadata))
    (prepared_dir / "test_dates.csv").write_text("test_date\n")
    captured = {}
    monkeypatch.setattr("autodelphirf.models.delphirf_backend.rscript_executable", lambda: "Rscript")

    def fake_run(command, check=False, stdout=None, stderr=None):
        captured["command"] = command
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("autodelphirf.models.delphirf_backend.subprocess.run", fake_run)
    config = SimpleNamespace(prepared_dir=prepared_dir, schedule_file="test_dates.csv",
                             genuine_training=True, genuine_testing=True, **config_fields)
    train_delphirf(config, pd.DataFrame(), pd.DataFrame(), {"delphirf": "RevRoute DelphiRF"},
                   tmp_path / "predictions.csv.gz")
    return captured["command"]


def test_the_r_training_call_gets_the_flag_only_when_on(tmp_path, monkeypatch):
    command = _train_command(tmp_path, monkeypatch)
    assert command[command.index("--revision-offset") + 1] == "true"
    assert "--revision-offset" not in _train_command(tmp_path, monkeypatch, delphirf_revision_offset=False)
    command = _train_command(tmp_path, monkeypatch, delphirf_revision_offset=True)
    assert command[command.index("--revision-offset") + 1] == "true"


def test_the_raw_config_accepts_the_setting(tmp_path):
    path = tmp_path / "raw.json"
    base = {"name": "x", "archive": "a.csv"}
    path.write_text(json.dumps({**base, "delphirf_revision_offset": True}))
    arguments = cli._load_raw_config(argparse.Namespace(raw_config=str(path)))
    assert arguments.delphirf_revision_offset is True
    path.write_text(json.dumps({**base, "delphirf_revision_offset": 1}))
    with pytest.raises(ValueError, match="delphirf_revision_offset must be true or false"):
        cli._load_raw_config(argparse.Namespace(raw_config=str(path)))


def _frozen_run(tmp_path, case_selection):
    # As in test_cli.py: a first run's preparation record and analysis contract.
    (tmp_path / "sel").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "sel" / "preparation.json").write_text(json.dumps({
        "resolved_preprocessing": {"start_date": "2022-01-01"},
        "case_selection": case_selection}))
    (tmp_path / "results" / "analysis_contract.json").write_text(json.dumps({"settings": {
        "ref_lag": 21, "temporal_resol": "daily", "lag_terms": [7, 14],
        "training_days": 365, "smoothed": False, "testing_days": 7}}))


@pytest.mark.parametrize("case_selection, frozen", [
    ({"delphirf_revision_offset": True}, True),
    # A first run prepared before the option existed fitted the target.
    ({}, False)])
def test_update_inherits_the_first_runs_offset(tmp_path, case_selection, frozen):
    _frozen_run(tmp_path, case_selection)
    arguments = cli._apply_frozen_update_settings(argparse.Namespace(out=str(tmp_path), name="sel"))
    assert arguments.delphirf_revision_offset is frozen


def test_update_refuses_a_different_offset(tmp_path):
    _frozen_run(tmp_path, {})
    with pytest.raises(ValueError, match="delphirf_revision_offset is frozen at false"):
        cli._apply_frozen_update_settings(argparse.Namespace(
            out=str(tmp_path), name="sel", delphirf_revision_offset=True))
