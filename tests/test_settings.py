"""One definition of the run settings: defaults and validation agree everywhere they are read or written."""
from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import fields

import pytest

from autodelphirf.app import cli
from autodelphirf.core.config import DatasetConfig, load_dataset_config, write_resolved_config
from autodelphirf.core.resources import load_resource
from autodelphirf.core.settings import (CASE_SELECTION_SETTINGS, DATASET_SETTINGS, RAW_SETTINGS,
                                        SETTINGS, check_setting, default, read_settings)
from autodelphirf.pre_diagnosis.preparation import PreparationSpec, build_spec


def test_dataclass_and_function_defaults_come_from_the_table():
    config_defaults = {f.name: f.default for f in fields(DatasetConfig)}
    for name in DATASET_SETTINGS:
        if name in ("genuine_training", "genuine_testing"):
            continue                      # required DatasetConfig fields
        assert config_defaults[name] == default(name), name
    spec_defaults = {f.name: f.default for f in fields(PreparationSpec)}
    signature = inspect.signature(build_spec).parameters
    for name in RAW_SETTINGS:
        assert spec_defaults[name] == default(name), name
        assert signature[name].default == default(name), name


def test_fitting_defaults_are_the_shared_r_defaults():
    fitting = load_resource("fitting_settings.json")
    assert default("delphirf_revision_offset") is fitting["revision_offset"]["default"] is True
    assert default("naive_delphirf_extras_penalty") == fitting["naive_extras_penalty"]["default"]
    assert default("revroute_delphirf_extras_penalty") == fitting["revroute_extras_penalty"]["default"]
    assert SETTINGS["naive_delphirf_extras_penalty"].choices == ("fixed", "pivotal")


@pytest.mark.parametrize("name, bad", [
    ("delphirf_revision_offset", "yes"), ("naive_delphirf_extras_penalty", "pivc"),
    ("revroute_delphirf_extras_penalty", True), ("revroute_pool_resolution", 0.5),
    ("county_mode", "maybe"), ("chunked_backtest", 1), ("calibration_assessment", "on"),
    ("revroute_pool_workers", 0), ("backtest_by_origin", None)])
def test_one_validation_everywhere(tmp_path, name, bad):
    with pytest.raises(ValueError, match=name):
        check_setting(name, bad)
    if SETTINGS[name].dataset:
        path = tmp_path / "d.json"
        path.write_text(json.dumps({"name": "x", "prepared_dir": "p", "output_dir": "o",
                                    "model_methods": ["delphirf"], name: bad}))
        with pytest.raises(ValueError, match=name):
            load_dataset_config(path)
    if SETTINGS[name].raw:
        raw = tmp_path / "raw.json"
        raw.write_text(json.dumps({"name": "x", "archive": "a.csv", name: bad}))
        with pytest.raises(ValueError, match=name):
            cli._load_raw_config(argparse.Namespace(raw_config=raw))


def test_the_resolved_config_records_every_setting(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"name": "x", "prepared_dir": "p", "output_dir": "o",
                                "model_methods": ["delphirf"], "calibration_assessment": False,
                                "naive_delphirf_extras_penalty": "pivotal"}))
    config = load_dataset_config(path)
    written = json.loads(write_resolved_config(config, tmp_path / "resolved.json").read_text())
    for name in DATASET_SETTINGS:
        assert written[name] == getattr(config, name), name
    assert written["calibration_assessment"] is False
    assert written["naive_delphirf_extras_penalty"] == "pivotal"
    # A resolved config loads back to the same settings.
    again = load_dataset_config(tmp_path / "resolved.json")
    assert {n: getattr(again, n) for n in DATASET_SETTINGS} == {n: getattr(config, n) for n in DATASET_SETTINGS}


def test_unknown_fields_are_errors_not_silently_dropped(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"name": "x", "prepared_dir": "p", "output_dir": "o",
                                "model_methods": ["delphirf"], "no_such_setting": True}))
    with pytest.raises(ValueError, match="no_such_setting"):
        load_dataset_config(path)


def test_raw_config_settings_absent_from_the_config_are_left_to_the_update(tmp_path):
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"name": "x", "archive": "a.csv"}))
    arguments = cli._load_raw_config(argparse.Namespace(raw_config=raw))
    assert arguments.genuine_training is True and arguments.genuine_testing is True
    for name in RAW_SETTINGS:
        if name not in ("genuine_training", "genuine_testing"):
            assert not hasattr(arguments, name), name
    assert read_settings({}, CASE_SELECTION_SETTINGS) == {n: default(n) for n in CASE_SELECTION_SETTINGS}
