"""The structured DelphiRF fitting specification: normal and batched fits get identical model parameters."""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from autodelphirf.core.quantiles import QUANTILE_TAUS
from autodelphirf.core.resources import resource_path
from autodelphirf.models import batched_fit
from autodelphirf.models.delphirf_backend import fit_spec, model_parameters
from autodelphirf.models.fit_spec import (FITTING_SETTINGS, TRAINING_R_FILES, BatchInputs, FitSpec,
                                          ModelParameters)

RESOLVED = {"reference_col": "reference_date", "report_col": "report_date", "geo_col": "geo_value",
            "value_cols": ["num", "denom"], "value_type": "fraction", "lag_terms": [7, 14],
            "weekday_groups": {"Wed": ["Wed"]}}


def config(**overrides):
    base = dict(prepared_dir=Path("/p"), schedule_file="test_dates.csv", genuine_training=True,
                genuine_testing=False, delphirf_revision_offset=False,
                naive_delphirf_extras_penalty="pivotal", revroute_delphirf_extras_penalty="fixed",
                revroute_fit_cores=3)
    base.update(overrides)
    return SimpleNamespace(**base)


def normal_spec(cfg=None):
    return fit_spec(cfg or config(), RESOLVED, Path("/raw.csv"), Path("/out/pred.csv.gz"),
                    {"delphirf": "RevRoute DelphiRF"}, model_dir=Path("/models"), model_mode="train",
                    save_models=True, pools=Path("/pools.csv"), issued_forecasts=None,
                    unresolved_only=False, schedule=pd.DataFrame({"fold_id": [4]}), latest_fold=9,
                    origin_dir=Path("/out/by_origin"))


def model_flags(command):
    """The command's flags that set the model (everything but paths, folds and batch inputs)."""
    names = {"--value-type", "--lag-terms", "--weekdays-json", "--genuine-training",
             "--genuine-testing", "--taus", "--denom-col", "--revision-offset",
             "--naive-extras-penalty", "--revroute-extras-penalty", "--model-backend", "--lp-solver",
             "--methods", "--fit-cores", "--model-mode", "--save-models", "--ref-col", "--report-col",
             "--geo-col", "--constant-geo", "--value-col", "--log1p-scale"}
    return {command[i]: command[i + 1] for i in range(6, len(command) - 1) if command[i] in names}


def test_normal_and_batched_fits_get_identical_model_parameters(tmp_path):
    spec = normal_spec()
    batch = spec.for_batch(tmp_path / "b" / "prepared", tmp_path / "b" / "pred.csv.gz", BatchInputs(
        specs=tmp_path / "specs.csv", fallback_ok=tmp_path / "ok.csv",
        constant_calendar=tmp_path / "cal.txt", raw_parts=tmp_path / "parts.rds", complete=False))
    assert batch.model == spec.model
    assert model_flags(batch.command()) == model_flags(spec.command())
    # Only the batch's own rows, output and batch inputs differ.
    normal, batched = spec.command(), batch.command()
    assert batched[2] == str(tmp_path / "b" / "prepared") and batched[5] == str(tmp_path / "b" / "pred.csv.gz")
    assert normal[:2] == batched[:2] and normal[3:5] == batched[3:5]
    assert batched[len(normal):] == batch.batch.flags()
    assert batched[6:len(normal)] == normal[6:]


def test_the_batched_path_builds_no_model_flags_of_its_own():
    source = Path(batched_fit.__file__).read_text()
    for flag in ("--taus", "--revision-offset", "--naive-extras-penalty", "--revroute-extras-penalty",
                 "--lag-terms", "--model-backend", "--lp-solver", "--weekdays-json", "--log1p-scale",
                 "--scale-releases"):
        assert flag not in source
    assert "spec.for_batch(" in source


def test_every_fitting_setting_is_passed_explicitly():
    command = normal_spec().command()
    flags = model_flags(command)
    assert flags["--revision-offset"] == "false"
    assert flags["--naive-extras-penalty"] == "pivotal"
    assert flags["--revroute-extras-penalty"] == "fixed"
    assert flags["--model-backend"] == FITTING_SETTINGS["model_backend"]["default"]
    assert flags["--lp-solver"] == FITTING_SETTINGS["lp_solver"]["default"]
    assert [float(t) for t in flags["--taus"].split(",")] == list(QUANTILE_TAUS)
    assert flags["--taus"] == ".01,.025,.1,.25,.5,.75,.9,.975,.99"
    assert flags["--denom-col"] == "denom"
    assert flags["--fit-cores"] == "3"
    assert command[command.index("--fold") + 1] == "4"
    assert command[command.index("--latest-fold") + 1] == "9"


def test_model_parameters_follow_the_config():
    params = model_parameters(config(), RESOLVED)
    assert params == ModelParameters(value_type="fraction", denom_col="denom", lag_terms=(7, 14),
                                     weekday_groups_json='{"Wed": ["Wed"]}', genuine_training=True,
                                     genuine_testing=False, revision_offset=False,
                                     naive_extras_penalty="pivotal", revroute_extras_penalty="fixed")
    # Adaptive scale by default: no --log1p-scale flag; a fixed one is passed through.
    assert params.log1p_scale is None and "--log1p-scale" not in params.flags()
    fixed = replace(params, log1p_scale=2.5).flags()
    assert fixed[fixed.index("--log1p-scale") + 1] == "2.5"
    # Offset and penalties are independent.
    assert replace(params, revision_offset=True).naive_extras_penalty == "pivotal"


def test_the_r_driver_sources_exactly_the_listed_helpers():
    entry = resource_path("train_delphirf.R").read_text()
    listed = re.search(r'for \(helper in c\((.*?)\)\) \{', entry, re.S).group(1)
    sourced = re.findall(r'"([^"]+\.R)"', listed)
    assert ["train_delphirf.R", *sourced] == list(TRAINING_R_FILES)
    for name in TRAINING_R_FILES:
        assert resource_path(name).is_file()


def test_r_and_python_share_the_fitting_settings():
    source = "\n".join(resource_path(name).read_text() for name in TRAINING_R_FILES)
    assert 'load_fitting_settings(resource_dir)' in source
    assert "get_choice_flag(fitting_settings$model_backend)" in source
    assert "fitting_settings$lambda" in source and "fitting_settings$gamma" in source
    assert "lambda = .1" not in source and "gamma = .1" not in source
    assert list(FITTING_SETTINGS["taus"]) == list(QUANTILE_TAUS)


def test_fit_spec_is_frozen():
    spec = normal_spec()
    assert isinstance(spec, FitSpec)
    try:
        spec.output = Path("/x")
    except Exception as error:   # dataclasses.FrozenInstanceError
        assert "cannot assign" in str(error)
    else:
        raise AssertionError("FitSpec must be immutable")
