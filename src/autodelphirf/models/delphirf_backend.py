"""Shared bridge to the installed DelphiRF estimator backend."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
from uuid import uuid4
import warnings

import pandas as pd

from ..pre_diagnosis.preparation import PreparationError, rscript_executable
from ..core.county_mode import setting as county_setting
from . import batched_fit
from .fit_spec import FitSpec, ModelParameters


def _preparation_metadata(prepared_dir: Path) -> dict:
    path = Path(prepared_dir) / "preparation.json"
    if not path.is_file():
        raise PreparationError(
            "real DelphiRF training needs preparation.json beside the prepared triangle; "
            "re-run `autodelphirf prepare` so the raw archive and feature settings are recorded")
    return json.loads(path.read_text())


def warn_incomplete(provenance: dict, output: Path) -> None:
    """Warn about failed fits and unforecast test rows recorded in a DelphiRF provenance."""
    failure_count = int(provenance.get("fit_failure_count", 0))
    if failure_count:
        failure_file = provenance.get("fit_failures_file", str(output) + ".fit_failures.csv")
        warnings.warn(
            f"DelphiRF completed with {failure_count} failed fit(s); "
            f"predictions are incomplete. Details: {failure_file}",
            RuntimeWarning,
            stacklevel=3,
        )
    dropped_count = int(provenance.get("dropped_test_row_count", 0))
    if dropped_count:
        dropped_file = provenance.get("dropped_test_rows_file",
                                      str(output) + ".dropped_test_rows.csv")
        warnings.warn(
            f"DelphiRF left {dropped_count} test row(s) unforecast because a predictor is "
            f"missing; they are reported as unavailable. Details: {dropped_file}",
            RuntimeWarning,
            stacklevel=3,
        )


def train_delphirf(config, prepared: pd.DataFrame, schedule: pd.DataFrame,
                    method_labels: dict[str, str], output: Path,
                    pools: Path | None = None, *, model_dir: Path | None = None,
                    model_mode: str = "train", issued_forecasts: Path | None = None,
                    unresolved_only: bool = False, latest_fold: int | None = None,
                    origin_dir: Path | None = None, save_models: bool = True,
                    scale_releases: Path | None = None) -> tuple[Path, float, dict]:
    """Fit already-resolved method strategies with the installed DelphiRF package.

    Each origin's predictions are also written, as soon as its fits finish, to
    ``origin_dir`` (default ``OUTPUT.by_origin``) as ``origin_NNN.csv.gz``. ``latest_fold``
    names the origin whose train-only pool fits are kept (default: the last origin of this
    call); a backtest run one origin at a time passes the schedule's last origin.

    ``save_models`` (default True) keeps the fitted models in ``model_dir`` for later updates. False keeps
    none: DelphiRF saves nothing it need not, any file it must write goes to a temporary folder removed
    after the fit, and fits that would only save a model for later are skipped. Forecasts are the same.
    """
    if not method_labels:
        raise ValueError("at least one DelphiRF method is required")
    metadata = _preparation_metadata(config.prepared_dir)
    resolved = metadata["resolved_preprocessing"]
    raw = Path(metadata["raw_archive"]).resolve()
    if model_mode not in {"train", "auto"}:
        raise ValueError("model_mode must be 'train' or 'auto'")
    if not save_models and model_mode != "train":
        raise ValueError("model_mode 'auto' reuses saved models, so it needs save_models=True")
    if save_models:
        default_model_dir = Path(getattr(config, "output_dir", Path(output).parent)) / "models"
        model_dir = Path(model_dir or default_model_dir).resolve()
        model_dir.mkdir(parents=True, exist_ok=True)
    else:
        model_dir = Path(tempfile.mkdtemp(prefix="autodelphirf_models_"))
    spec = fit_spec(config, resolved, raw, output, method_labels, model_dir=model_dir,
                    model_mode=model_mode, save_models=save_models, pools=pools,
                    issued_forecasts=issued_forecasts, unresolved_only=unresolved_only,
                    schedule=schedule, latest_fold=latest_fold, origin_dir=origin_dir,
                    scale_releases=scale_releases)
    command = spec.command()
    log_dir = Path(output).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = log_dir / f"delphirf_{stamp}_{uuid4().hex[:8]}.log"
    batch_rows = county_setting("fit_batch_rows")
    batched = batch_rows is not None and batched_fit.eligible(
        schedule, method_labels, pools, config.prepared_dir, model_mode=model_mode,
        unresolved_only=unresolved_only, issued_forecasts=issued_forecasts)
    began = perf_counter()
    returncode, batch_stats = 0, None
    try:
        if batched:   # county mode: one origin's fits in batches, each loading only its tasks' rows
            batch_stats = batched_fit.fit_in_batches(
                spec, config, schedule, pools, Path(output), origin_dir, batch_rows=int(batch_rows),
                workers=int(county_setting("fit_batch_workers", 1)), log_dir=log_dir)
        else:
            with log_path.open("w", encoding="utf-8") as log:
                returncode = subprocess.run(command, check=False, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        if not save_models:
            shutil.rmtree(model_dir, ignore_errors=True)
    if returncode:
        raise PreparationError(
            f"DelphiRF model training failed (Rscript exit {returncode}); "
            f"R output: {log_path}")
    seconds = perf_counter() - began
    provenance_path = Path(str(output) + ".provenance.json")
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    provenance["model_save_dir"] = str(model_dir) if save_models else None
    provenance["models_saved"] = save_models
    provenance["model_mode"] = model_mode
    provenance["training_log_file"] = None if batched else str(log_path)
    if batch_stats is not None:
        provenance["batched_fit"] = {**provenance.get("batched_fit", {}), **batch_stats}
    warn_incomplete(provenance, output)
    return Path(output), seconds, provenance


def model_parameters(config, resolved: dict) -> ModelParameters:
    """The model parameters of every DelphiRF fit of a run: the prepared dataset's resolved
    preprocessing (``preparation.json``) and the dataset config's fitting settings."""
    weekday_groups = json.dumps(
        resolved.get("weekday_groups", resolved.get("onehot_weekdays", {})) or {})
    return ModelParameters(
        value_type=resolved["value_type"],
        denom_col=resolved["value_cols"][1] if len(resolved["value_cols"]) > 1 else None,
        lag_terms=tuple(resolved["lag_terms"]), weekday_groups_json=weekday_groups,
        genuine_training=bool(getattr(config, "genuine_training", True)),
        genuine_testing=bool(getattr(config, "genuine_testing", True)),
        # Scale a of log1p(x / a): fixed when preparation recorded a number, else
        # adaptive, set by the R driver at each fold's cutoff.
        log1p_scale=resolved.get("log1p_scale"),
        revision_offset=bool(getattr(config, "delphirf_revision_offset", True)),
        naive_extras_penalty=getattr(config, "naive_delphirf_extras_penalty", "fixed"),
        revroute_extras_penalty=getattr(config, "revroute_delphirf_extras_penalty", "fixed"))


def fit_spec(config, resolved: dict, raw: Path, output: Path, method_labels: dict[str, str], *,
             model_dir: Path, model_mode: str, save_models: bool, pools: Path | None,
             issued_forecasts: Path | None, unresolved_only: bool, schedule: pd.DataFrame,
             latest_fold: int | None, origin_dir: Path | None,
             scale_releases: Path | None = None) -> FitSpec:
    """The ``train_delphirf.R`` call of a run (``models.fit_spec``); county mode's batches derive theirs
    from it (``FitSpec.for_batch``)."""
    # Older preparation.json files predate the explicit geo_col field and used
    # geo_value by convention. Only an explicit null means --no-geo.
    source_geo_col = resolved.get("geo_col", "geo_value")
    # An update executes exactly one origin of the full calendar. R reads the
    # full schedule file, so name that origin; otherwise every historical origin
    # would be refitted or reloaded and predicted again.
    fold = None
    if "fold_id" in schedule:
        folds = pd.Series(schedule["fold_id"]).dropna().astype(int).unique()
        if len(folds) != 1:
            raise ValueError("a selected update schedule must contain exactly one origin")
        fold = int(folds[0])
    # Every method trains from the prepared triangle alone; the raw archive's path is
    # passed for the R script's fixed call shape and is not read.
    return FitSpec(
        rscript=rscript_executable(), prepared_dir=Path(config.prepared_dir), raw_archive=raw,
        schedule_path=Path(config.prepared_dir) / config.schedule_file, output=Path(output),
        reference_col=resolved["reference_col"], report_col=resolved["report_col"],
        geo_col=source_geo_col or "geo_value",
        constant_geo=resolved.get("constant_geo", "single_location") if source_geo_col is None else "",
        value_col=resolved["value_cols"][0], methods=tuple(method_labels.values()),
        model=model_parameters(config, resolved), model_save_dir=Path(model_dir),
        model_mode=model_mode, save_models=save_models, revroute_pools=pools,
        fit_cores=int(getattr(config, "revroute_fit_cores", 1)),
        issued_forecasts=issued_forecasts, unresolved_only=unresolved_only, fold=fold,
        latest_fold=latest_fold, origin_dir=origin_dir, scale_releases=scale_releases)


__all__ = ["fit_spec", "model_parameters", "train_delphirf", "warn_incomplete"]
