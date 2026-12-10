"""naive_delphirf_pivc: Naive DelphiRF fits use PIVC (pivotal extras penalty + clipping); off by default."""
import argparse
import json

import pytest

from autodelphirf.app import cli
from autodelphirf.core.config import load_dataset_config, write_resolved_config
from autodelphirf.core.resources import resource_path
from test_revision_offset import _frozen_run, _train_command


def test_the_setting_defaults_to_off_and_must_be_a_boolean(tmp_path):
    base = {"name": "x", "prepared_dir": "p", "output_dir": "o", "model_methods": ["delphirf"]}
    path = tmp_path / "d.json"
    path.write_text(json.dumps(base))
    assert load_dataset_config(path).naive_delphirf_pivc is False
    path.write_text(json.dumps({**base, "naive_delphirf_pivc": True}))
    config = load_dataset_config(path)
    assert config.naive_delphirf_pivc is True
    resolved = json.loads(write_resolved_config(config, tmp_path / "r.json").read_text())
    assert resolved["naive_delphirf_pivc"] is True
    path.write_text(json.dumps({**base, "naive_delphirf_pivc": "yes"}))
    with pytest.raises(ValueError, match="naive_delphirf_pivc"):
        load_dataset_config(path)


def test_the_r_training_call_always_states_the_setting(tmp_path, monkeypatch):
    def flag(**fields):
        command = _train_command(tmp_path, monkeypatch, **fields)
        assert command.count("--naive-pivc") == 1
        return command[command.index("--naive-pivc") + 1]
    assert flag() == "false"
    assert flag(naive_delphirf_pivc=False) == "false"
    assert flag(naive_delphirf_pivc=True) == "true"


def test_the_raw_config_accepts_the_setting(tmp_path):
    path = tmp_path / "raw.json"
    base = {"name": "x", "archive": "a.csv"}
    path.write_text(json.dumps({**base, "naive_delphirf_pivc": True}))
    arguments = cli._load_raw_config(argparse.Namespace(raw_config=str(path)))
    assert arguments.naive_delphirf_pivc is True
    path.write_text(json.dumps({**base, "naive_delphirf_pivc": 1}))
    with pytest.raises(ValueError, match="naive_delphirf_pivc must be true or false"):
        cli._load_raw_config(argparse.Namespace(raw_config=str(path)))


@pytest.mark.parametrize("case_selection, frozen", [
    ({"naive_delphirf_pivc": True}, True),
    # A first run prepared before the option existed used the fixed penalty.
    ({}, False)])
def test_update_inherits_the_first_runs_setting(tmp_path, case_selection, frozen):
    _frozen_run(tmp_path, case_selection)
    arguments = cli._apply_frozen_update_settings(argparse.Namespace(out=str(tmp_path), name="sel"))
    assert arguments.naive_delphirf_pivc is frozen


def test_update_refuses_a_different_setting(tmp_path):
    _frozen_run(tmp_path, {})
    with pytest.raises(ValueError, match="naive_delphirf_pivc is frozen at false"):
        cli._apply_frozen_update_settings(argparse.Namespace(
            out=str(tmp_path), name="sel", naive_delphirf_pivc=True))


def test_the_r_driver_applies_pivc_to_naive_fits_only():
    source = resource_path("train_delphirf.R").read_text()
    assert 'naive_pivc <- get_bool_flag("naive-pivc", FALSE)' in source
    assert 'list(extras_penalty = "pivotal", extras_c = 1.1, extras_clip = c(0.005, 0.995))' in source
    # Off is stated explicitly too, whenever DelphiRF has the options.
    assert 'list(extras_penalty = "fixed", extras_clip = NULL)' in source
    # Only the Naive DelphiRF call gets them; the multi-fit (RevRoute pool) call does not.
    assert 'offset_args, if (identical(method, "Naive DelphiRF")) naive_extras_args)' in source
    assert source.count("naive_extras_args") == 2
