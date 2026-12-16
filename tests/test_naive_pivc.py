"""Method-specific fixed/pivotal penalties for DelphiRF's extra predictors."""
import argparse
import json

import pytest

from autodelphirf.models.fit_spec import training_r_source
from autodelphirf.app import cli
from autodelphirf.core.config import load_dataset_config, write_resolved_config
from autodelphirf.core.resources import resource_path
from test_revision_offset import _frozen_run, _train_command


BASE = {"name": "x", "prepared_dir": "p", "output_dir": "o",
        "model_methods": ["delphirf"]}


def test_penalties_default_to_fixed_and_are_written_explicitly(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps(BASE))
    config = load_dataset_config(path)
    assert config.naive_delphirf_extras_penalty == "fixed"
    assert config.revroute_delphirf_extras_penalty == "fixed"
    resolved = json.loads(write_resolved_config(config, tmp_path / "r.json").read_text())
    assert resolved["naive_delphirf_extras_penalty"] == "fixed"
    assert resolved["revroute_delphirf_extras_penalty"] == "fixed"


@pytest.mark.parametrize("name", ["naive_delphirf_extras_penalty",
                                  "revroute_delphirf_extras_penalty"])
def test_each_method_accepts_only_fixed_or_pivotal(tmp_path, name):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({**BASE, name: "pivotal"}))
    assert getattr(load_dataset_config(path), name) == "pivotal"
    path.write_text(json.dumps({**BASE, name: "lasso"}))
    with pytest.raises(ValueError, match=name):
        load_dataset_config(path)


def test_r_training_call_always_states_both_penalties(tmp_path, monkeypatch):
    command = _train_command(
        tmp_path, monkeypatch, naive_delphirf_extras_penalty="pivotal",
        revroute_delphirf_extras_penalty="fixed")
    assert command[command.index("--naive-extras-penalty") + 1] == "pivotal"
    assert command[command.index("--revroute-extras-penalty") + 1] == "fixed"


def test_raw_config_accepts_both_penalties(tmp_path):
    path = tmp_path / "raw.json"
    base = {"name": "x", "archive": "a.csv"}
    path.write_text(json.dumps({**base, "naive_delphirf_extras_penalty": "pivotal",
                                "revroute_delphirf_extras_penalty": "pivotal"}))
    arguments = cli._load_raw_config(argparse.Namespace(raw_config=str(path)))
    assert arguments.naive_delphirf_extras_penalty == "pivotal"
    assert arguments.revroute_delphirf_extras_penalty == "pivotal"


@pytest.mark.parametrize("case_selection, naive, revroute", [
    ({"naive_delphirf_extras_penalty": "pivotal",
      "revroute_delphirf_extras_penalty": "pivotal"}, "pivotal", "pivotal"),
    ({}, "fixed", "fixed")])
def test_update_inherits_the_first_runs_penalties(tmp_path, case_selection, naive, revroute):
    _frozen_run(tmp_path, case_selection)
    arguments = cli._apply_frozen_update_settings(argparse.Namespace(out=str(tmp_path), name="sel"))
    assert arguments.naive_delphirf_extras_penalty == naive
    assert arguments.revroute_delphirf_extras_penalty == revroute


def test_update_refuses_a_different_penalty(tmp_path):
    _frozen_run(tmp_path, {})
    with pytest.raises(ValueError, match="revroute_delphirf_extras_penalty is frozen"):
        cli._apply_frozen_update_settings(argparse.Namespace(
            out=str(tmp_path), name="sel", revroute_delphirf_extras_penalty="pivotal"))


def test_r_driver_selects_penalty_by_method():
    source = training_r_source()
    settings = resource_path("fitting_settings.json").read_text()
    # One definition of each penalty's flag, default and choices, shared with Python.
    assert '"naive_extras_penalty": {"flag": "naive-extras-penalty", "default": "fixed"' in settings
    assert '"revroute_extras_penalty": {"flag": "revroute-extras-penalty", "default": "fixed"' in settings
    assert '"pivotal": {"extras_penalty": "pivotal", "extras_c": 1.1, "extras_clip": [0.005, 0.995]}' in settings
    assert "naive_extras_penalty <- get_choice_flag(fitting_settings$naive_extras_penalty)" in source
    assert "revroute_extras_penalty <- get_choice_flag(fitting_settings$revroute_extras_penalty)" in source
    # RevRoute and Naive follow their own settings; every other DelphiRF method stays fixed.
    assert '"RevRoute DelphiRF" = revroute_extras_penalty' in source
    assert '"Naive DelphiRF" = naive_extras_penalty' in source
    # One construction of the penalty arguments, used by every fit through the shared policy.
    assert source.count("extras_args <- function(") == 1
    assert "extras_args(method_extras_penalty(method)," in source
    # Single fits and the memory-efficient multi-fit path (also county mode's batches) both take
    # their DelphiRF arguments from fit_policy_args().
    assert "), fit_policy_args(method, fold))" in source                 # revision_forecast()
    assert "fit_policy_args(method, fold, multi = TRUE))) else list()" in source   # multi()