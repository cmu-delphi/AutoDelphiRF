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
from ..core.resources import resource_path
from . import batched_fit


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
    # Only the similarity-weighted comparator reads raw release profiles; every
    # other method trains from the prepared triangle alone.
    if "Similarity-weighted DelphiRF" in method_labels.values() and not raw.is_file():
        raise PreparationError(
            f"Similarity-weighted DelphiRF reads the raw archive, which no longer exists: {raw}")
    names = ",".join(method_labels.values())
    weekday_groups = json.dumps(
        resolved.get("weekday_groups", resolved.get("onehot_weekdays", {})) or {})
    # Older preparation.json files predate the explicit geo_col field and used
    # geo_value by convention. Only an explicit null means --no-geo.
    source_geo_col = resolved.get("geo_col", "geo_value")
    training_geo_col = source_geo_col or "geo_value"
    constant_geo = resolved.get("constant_geo", "single_location") if source_geo_col is None else ""
    genuine_training = bool(getattr(config, "genuine_training", True))
    genuine_testing = bool(getattr(config, "genuine_testing", True))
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
    command = [rscript_executable(), str(resource_path("train_delphirf.R")),
               str(config.prepared_dir), str(raw),
               str(Path(config.prepared_dir) / config.schedule_file), str(output),
               "--ref-col", resolved["reference_col"],
               "--report-col", resolved["report_col"],
               "--geo-col", training_geo_col, "--constant-geo", constant_geo,
               "--value-col", resolved["value_cols"][0],
               "--value-type", resolved["value_type"],
               "--lag-terms", ",".join(map(str, resolved["lag_terms"])),
               "--weekdays-json", weekday_groups, "--methods", names,
               "--genuine-training", str(genuine_training).lower(),
               "--genuine-testing", str(genuine_testing).lower(),
               "--model-save-dir", str(model_dir), "--model-mode", model_mode,
               "--save-models", "true" if save_models else "false",
               "--taus", ".01,.025,.1,.25,.5,.75,.9,.975,.99"]
    if len(resolved["value_cols"]) > 1:
        command += ["--denom-col", resolved["value_cols"][1]]
    if pools is not None:
        command += ["--revroute-pools", str(pools),
                    "--fit-cores", str(int(getattr(config, "revroute_fit_cores", 1)))]
    # Always explicit, so the R driver never falls back on its own default.
    revision_offset = bool(getattr(config, "delphirf_revision_offset", True))
    command += ["--revision-offset", "true" if revision_offset else "false"]
    # Scale a of the working scale log1p(x / a): fixed when preparation recorded a
    # number; otherwise adaptive, set by the R driver at each fold's cutoff.
    log1p_scale = resolved.get("log1p_scale")
    if log1p_scale is not None:
        command += ["--log1p-scale", repr(float(log1p_scale))]
    naive_pivc = bool(getattr(config, "naive_delphirf_pivc", False))
    command += ["--naive-pivc", "true" if naive_pivc else "false"]
    if issued_forecasts is not None:
        command += ["--issued-forecasts", str(issued_forecasts)]
    if unresolved_only:
        command += ["--unresolved-only", "true"]
    # An update executes exactly one origin of the full calendar. R reads the
    # full schedule file, so name that origin; otherwise every historical origin
    # would be refitted or reloaded and predicted again.
    if "fold_id" in schedule:
        folds = pd.Series(schedule["fold_id"]).dropna().astype(int).unique()
        if len(folds) != 1:
            raise ValueError("a selected update schedule must contain exactly one origin")
        command += ["--fold", str(int(folds[0]))]
    if latest_fold is not None:
        command += ["--latest-fold", str(int(latest_fold))]
    if scale_releases is not None:
        # The prepared folder holds only part of each location's history (the chunked
        # backtest's slice): the adaptive scales are measured from these releases.
        command += ["--scale-releases", str(scale_releases)]
    if origin_dir is not None:
        command += ["--origin-dir", str(origin_dir)]
    log_dir = Path(output).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = log_dir / f"delphirf_{stamp}_{uuid4().hex[:8]}.log"
    batch_rows = county_setting("fit_batch_rows")
    batched = batch_rows is not None and batched_fit.eligible(
        command, schedule, method_labels, pools, config.prepared_dir, model_mode=model_mode,
        unresolved_only=unresolved_only, issued_forecasts=issued_forecasts)
    began = perf_counter()
    returncode, batch_stats = 0, None
    try:
        if batched:   # county mode: one origin's fits in batches, each loading only its tasks' rows
            batch_stats = batched_fit.fit_in_batches(
                command, config, schedule, pools, Path(output), origin_dir, batch_rows=int(batch_rows),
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


__all__ = ["train_delphirf", "warn_incomplete"]
