"""The pipeline orchestrator: input validation, case construction, model execution, prediction
standardization, assessment and output writing, for normal, county (chunked) and update runs.

Orchestration only: each step's logic lives in ``case_construction``, ``methods``,
``prediction_standardization``, ``assessment_pipeline`` and ``operational``.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..core.config import DatasetConfig, write_resolved_config
from ..core.context import attach_issued_context
from ..core.history import enforce_target_maturity, target_as_of_date, validate_target_dates
from ..core.io import describe_skipped_locations, load_prepared_triangles, read_skipped_locations
from ..pre_diagnosis.diagnosis import diagnose_prepared_data
from .assessment_pipeline import (assess_forecasts, write_assessment_tables,
                                  write_forecast_reassessment, write_web_metric_tables)
from .case_construction import (build_cases, cases_by_origin, check_cleaning_contract,
                                forecast_params, modeling_profile_of, normalize_lag_dtypes,
                                resolve_run_target_lag, training_windows)
from .methods import DELPHIRF_METHODS, train_requested_delphirf
from .prediction_standardization import (check_working_scale, merge_comparator_predictions,
                                         standardize_predictions)


def write_runtime_tables(output: Path, timing: pd.DataFrame, params: dict, config: DatasetConfig,
                         requested_delphirf, delphirf_seconds: float) -> pd.DataFrame:
    """Write per-origin and per-method runtime tables; return the per-method table."""
    timing.to_csv(output / "runtime_by_origin.csv", index=False)
    runtime_rows = [{"method": "baseline_null", "timing_status": "fresh", "shared_seconds": 0.,
                     "incremental_seconds": 0., "standalone_total_seconds": 0.}]
    for method in config.comparator_methods:
        fresh = method in requested_delphirf
        runtime_rows.append({"method": method,
            "timing_status": "fresh installed DelphiRF fit" if fresh else "prediction import; model-fit runtime unavailable",
            "shared_seconds": 0. if fresh else np.nan,
            "incremental_seconds": delphirf_seconds if fresh else np.nan,
            "standalone_total_seconds": delphirf_seconds if fresh else np.nan})
    runtime = pd.DataFrame(runtime_rows)
    runtime.to_csv(output / "runtime_by_method.csv", index=False)
    return runtime

def issue_forecasts(cases: pd.DataFrame, prepared: pd.DataFrame, schedule: pd.DataFrame,
                    config: DatasetConfig, params: dict, *, should_stop=None, record_stage=None,
                    began: float | None = None, allow_empty_comparator: bool = False):
    """Forecast cases (``build_cases``) -> ``(wide, long, timing)``: issued context, the cases by origin, the
    comparator (DelphiRF) predictions, and the standardized long rows with their scores.

    Row by row: a case's rows depend only on its own location's prepared rows and comparator rows,
    so the chunked backtest (``workflow.county_backtest``) calls this one location chunk at a time.
    """
    record_stage = record_stage or (lambda name, began: None)
    stage = perf_counter() if began is None else began
    cases = attach_issued_context(cases, prepared)
    record_stage("case_construction_and_features", stage)
    stage = perf_counter()
    wide, timing = cases_by_origin(cases, training_windows(schedule), should_stop=should_stop)
    record_stage("revroute_execution", stage)
    if config.comparator_file:
        stage = perf_counter()
        wide = merge_comparator_predictions(wide, config,
                                            allow_empty_comparator=allow_empty_comparator)
        record_stage("external_comparator_ingestion", stage)
    stage = perf_counter()
    long = standardize_predictions(wide, config)
    # A failed model forecast is recorded as unavailable (model_available False,
    # no prediction), in the ledger as everywhere else. Its case is issued once
    # and never forecast again by a later update.
    record_stage("standardize_predictions", stage)
    return wide, long, timing


def run_pipeline(config: DatasetConfig, diagnosis_only: bool = False, should_stop=None,
                 *, model_mode: str = "train", incremental_update: bool = False,
                 post_assessment: bool = True, calibration: bool = False,
                 pit: bool = False, save_models: bool = True) -> dict:
    """``save_models`` (default True) keeps the fitted DelphiRF models in ``results/models`` so a later
    ``update`` can reuse them; False keeps none (same forecasts, no reusable deployment)."""
    if not save_models and (incremental_update or model_mode != "train"):
        raise ValueError("an update reuses the saved models, so it cannot run with save_models=False")
    # County mode: by default the backtest runs chunk by chunk, never holding the whole triangle in memory.
    from .county_backtest import chunked_backtest_choice, run_county_backtest
    chunked, reasons = chunked_backtest_choice(
        config, diagnosis_only=diagnosis_only, model_mode=model_mode, incremental_update=incremental_update,
        calibration=calibration, pit=pit)
    if chunked:
        return run_county_backtest(config, post_assessment=post_assessment, save_models=save_models)
    if reasons:
        print("County mode: loading the whole prepared triangle rather than running the chunked backtest, "
              f"because {'; '.join(reasons)}.", flush=True)
    started = perf_counter()
    pipeline_timings = []
    def record_stage(name, began):
        pipeline_timings.append({"stage": name, "seconds": perf_counter() - began})
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    from .operational import (append_forecast_ledger, ensure_analysis_contract,
                              exclude_issued_cases, raw_archive_state,
                              read_autodelphirf_preparation, recorded_archive_state,
                              read_deployment_origin, read_forecast_ledger,
                              refresh_forecast_ledger_truth, select_update_schedule,
                              write_deployment_origin, write_model_manifest)
    stage = perf_counter()
    preparation = read_autodelphirf_preparation(config.prepared_dir)
    check_cleaning_contract(config, preparation)
    prepared = load_prepared_triangles(config.prepared_dir)
    # A location preparation could not build is absent from every forecast and
    # score below, so say which and why; the run manifest keeps the record with the results.
    skipped_locations = read_skipped_locations(config.prepared_dir)
    if not skipped_locations.empty:
        print(f"{len(skipped_locations)} location(s) were skipped during preparation and are "
              "not forecast or evaluated:", flush=True)
        print("\n".join(describe_skipped_locations(skipped_locations)), flush=True)
    ensure_analysis_contract(config.prepared_dir, output)
    prepared = normalize_lag_dtypes(prepared)
    for column in ("reference_date", "report_date", "target_date"):
        prepared[column] = pd.to_datetime(prepared[column])
    config = replace(config, working_scale=check_working_scale(prepared, config))
    record_stage("load_prepared_data", stage)
    stage = perf_counter()
    full_schedule = pd.read_csv(config.prepared_dir / config.schedule_file,
                                parse_dates=["test_date", "experiment_end_date"])
    # County mode (core.county_mode): same results, computed in less memory and time for many locations.
    from ..core.county_mode import active as county_mode_active, resolve_county_mode
    locations = int(prepared.geo_value.nunique()) if "geo_value" in prepared else 1
    resolution = (str(full_schedule["temporal_resolution"].iloc[0])
                  if "temporal_resolution" in full_schedule and len(full_schedule) else "daily")
    county = resolve_county_mode(getattr(config, "county_mode", "auto"), locations, resolution)
    county_record = {"setting": getattr(config, "county_mode", "auto"), "active": county,
                     "locations": locations, "temporal_resolution": resolution}
    if county:
        print(f"County mode on ({locations:,} locations, {resolution} data): memory-lean exact pooling, "
              "one origin at a time. The results are the same as without it.", flush=True)
        if save_models:
            print("Fitted models are saved (results/models) and can take a lot of disk at this size; "
                  "`autodelphirf run --no-save-models` keeps none (same forecasts).", flush=True)
        config = replace(config, backtest_by_origin=True)
    existing_ledger = read_forecast_ledger(output) if incremental_update else pd.DataFrame()
    retraining_required = None
    if incremental_update:
        schedule, retraining_required = select_update_schedule(
            full_schedule, read_deployment_origin(output))
    else:
        schedule = full_schedule
    modeling_profile = modeling_profile_of(config, preparation)
    summary, missingness = diagnose_prepared_data(prepared, full_schedule, modeling_profile)
    (output / "diagnostics").mkdir(exist_ok=True)
    (output / "diagnostics" / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    missingness.to_csv(output / "diagnostics" / "missingness.csv", index=False)
    record_stage("input_diagnosis", stage)
    if diagnosis_only:
        return summary
    resolved = resolve_run_target_lag(config, schedule, preparation, output)
    # One target definition for training, scoring, calibration, reliability and
    # the ledger: the prepared target_date (t + L), used as stored, and the
    # as-of date recorded at preparation.
    target_column = str(schedule.target_column.iloc[0])
    validate_target_dates(prepared, resolved)
    as_of_date = target_as_of_date(full_schedule)
    prepared = enforce_target_maturity(prepared, as_of_date)
    if incremental_update:
        truth_update = refresh_forecast_ledger_truth(
            prepared, target_column, config.working_scale, output, as_of_date=as_of_date)
        existing_ledger = read_forecast_ledger(output)
        issued_forecasts_file = output / "_issued_forecast_cases.csv"
        issued_columns = ["cutoff", "geo_value", "reference_date", "report_date",
                          "target_date", "lag"]
        (existing_ledger[issued_columns].drop_duplicates()
         if not existing_ledger.empty else pd.DataFrame(columns=issued_columns)).to_csv(
             issued_forecasts_file, index=False)
        incremental_cases = exclude_issued_cases(
            build_cases(prepared, schedule, config.genuine_testing),
            existing_ledger)
    else:
        truth_update = None
        issued_forecasts_file = None
        incremental_cases = None
    # Every DelphiRF-labelled method crosses one auditable boundary into the
    # installed R package. RevRoute itself contributes only the per-origin
    # task pools consumed by the default ``delphirf`` method.
    requested_delphirf = tuple(
        method for method in config.model_methods if method in DELPHIRF_METHODS)
    delphirf_seconds, delphirf_provenance = 0., None
    # Retraining is scheduled by calendar origin, independently of whether a
    # report happens to arrive on that date.  A quiet retraining date must
    # still persist the new models for the next release; it simply produces no
    # forecasts during this update.
    should_run_delphirf = (
        not incremental_update or retraining_required or not incremental_cases.empty
    )
    if requested_delphirf and should_run_delphirf:
        # DelphiRF returns paired reporting- and working-scale predictions.
        # AutoDelphiRF preserves both without independently inverting the
        # model output.
        trained = output / "_delphirf_predictions.csv.gz"
        model_dir = output / "models" if save_models else None
        state_dir = output / "stage2_states"      # county mode: memory-mapped stage-2 pool states
        with county_mode_active(state_dir) if county else nullcontext():
            _, delphirf_seconds, delphirf_provenance = train_requested_delphirf(
                config, prepared, schedule, requested_delphirf, trained,
                model_dir=model_dir, model_mode=model_mode,
                issued_forecasts=issued_forecasts_file,
                unresolved_only=incremental_update, save_models=save_models)
        if county and state_dir.is_dir() and not any(state_dir.iterdir()):
            state_dir.rmdir()                    # its files are anonymous and gone once stage 2 ends
        # Without saved models there is no deployment a later update could reuse: no model manifest
        # and no deployment origin (a later update then starts a new deployment).
        if save_models:
            write_model_manifest(model_dir, output, delphirf_provenance)
            if incremental_update and retraining_required:
                write_deployment_origin(output, pd.Timestamp(schedule.test_date.iloc[0]))
            elif not incremental_update:
                # A retrospective run trains every scheduled origin and leaves the
                # final one ready for operational use.  Persist that fact alongside
                # the saved models so the first later update can reuse it directly
                # instead of treating the deployment as uninitialized.
                write_deployment_origin(output, pd.to_datetime(schedule.test_date).max())
        config = replace(
            config, comparator_file=trained,
            comparator_methods={**config.comparator_methods,
                                **{name: DELPHIRF_METHODS[name]
                                   for name in requested_delphirf}},
            comparator_quantile_template="q{tau:g}")
    # Freeze every effective default. This is the restart boundary used by
    # ``autodelphirf assess``; it is intentionally written before post-forecast
    # work begins.
    write_resolved_config(config, output / "resolved_config.json")
    stage = perf_counter()
    cases = (incremental_cases if incremental_update else
             build_cases(prepared, schedule, config.genuine_testing))
    if cases.empty:
        if incremental_update:
            reassessment = (write_forecast_reassessment(output, existing_ledger)
                            if post_assessment and not existing_ledger.empty else None)
            raw_update = raw_archive_state(config.prepared_dir, output)
            manifest = {
                "dataset": config.name, "cases": 0, "origins": 0,
                "methods": list(config.model_methods), "incremental_update": True,
                "retraining_required": retraining_required,
                "new_forecasts": 0, "truth_update": truth_update,
                "reassessment": reassessment,
                "raw_archive_update": raw_update,
                "forecast_ledger": {"path": str(output / "forecast_ledger.csv.gz"),
                                    "previous_rows": len(existing_ledger), "new_rows": 0,
                                    "total_rows": len(existing_ledger)},
                "wall_seconds": perf_counter() - started,
            }
            (output / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2, default=str) + "\n")
            return manifest
        raise ValueError("the configured test windows produced no forecast cases")
    params = forecast_params(config, schedule, resolved)
    wide, long, timing = issue_forecasts(
        cases, prepared, schedule, config, params, should_stop=should_stop,
        record_stage=record_stage, began=stage, allow_empty_comparator=incremental_update)
    stage = perf_counter()
    scored_long = long[long.truth.notna()].copy()
    if not post_assessment:
        if incremental_update:
            raise ValueError("an update always assesses its newly issued forecasts; "
                             "post_assessment=False applies to a full run only")
        # Predictions and their evaluation (truth, AE, WIS, relative error) only.
        # Calibration, reliability, bootstrap and the report are left to a later
        # `autodelphirf assess`, which restarts from the files written here.
        long.to_csv(output / "predictions.csv.gz", index=False, compression="gzip")
        # The run has recorded its deployment origin, so a later update needs
        # the issued forecasts too; the ledger is part of the predictions.
        ledger = append_forecast_ledger(long, output)
        write_runtime_tables(output, timing, params, config, requested_delphirf, delphirf_seconds)
        manifest = {"dataset": config.name, "cases": len(wide),
                    "origins": int(wide.cutoff.nunique()),
                    "methods": list(config.model_methods), "evaluation_scale": "reporting",
                    "working_scale": config.working_scale,
                    "wall_seconds": perf_counter() - started, "method_params": params,
                    "delphirf_provenance": delphirf_provenance, "model_mode": model_mode,
                    "models_saved": save_models, "county_mode": county_record,
                    "post_assessment": False, "forecast_ledger": ledger,
                    "delphirf_seconds": delphirf_seconds,
                    "skipped_locations": skipped_locations.to_dict("records")}
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        pd.DataFrame(pipeline_timings).to_csv(output / "runtime_pipeline_stages.csv", index=False)
        return manifest
    if incremental_update:
        # The new forecasts enter the ledger first: their assessment reads it.
        ledger = append_forecast_ledger(long, output)
    reliability_outputs = assess_forecasts(long, scored_long, config, output,
                                           incremental_update=incremental_update,
                                           calibration=calibration, pit=pit)
    record_stage("calibration_and_reliability", stage)
    long.to_csv(output / "predictions.csv.gz", index=False, compression="gzip")
    if not incremental_update:
        ledger = append_forecast_ledger(long, output)
    stage = perf_counter()
    reassessment = write_forecast_reassessment(output)
    record_stage("forecast_reassessment", stage)
    # An update has just re-prepared from the current raw archive; a rerun of
    # an already-prepared dataset uses the state recorded at preparation and
    # never rereads the raw archive.
    raw_update = (raw_archive_state(config.prepared_dir, output) if incremental_update
                  else recorded_archive_state(config.prepared_dir, output))
    write_assessment_tables(reliability_outputs, output, calibration=calibration, pit=pit,
                            incremental_update=incremental_update, new_forecast_rows=len(long),
                            truth_update=truth_update)
    write_runtime_tables(output, timing, params, config, requested_delphirf,
                         delphirf_seconds)
    manifest = {"dataset": config.name, "cases": len(wide), "origins": int(wide.cutoff.nunique()),
                "methods": list(config.model_methods), "evaluation_scale": "reporting",
                "working_scale": config.working_scale, "wall_seconds": perf_counter() - started,
                "method_params": params,
                "delphirf_provenance": delphirf_provenance,
                "calibration_assessment": config.calibration_assessment,
                "model_mode": model_mode, "models_saved": save_models, "county_mode": county_record,
                "forecast_ledger": ledger,
                "reassessment": reassessment,
                "incremental_update": incremental_update,
                "retraining_required": retraining_required,
                "new_forecasts": len(long) if incremental_update else None,
                "truth_update": truth_update,
                "raw_archive_update": raw_update,
                "skipped_locations": skipped_locations.to_dict("records")}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    stage = perf_counter()
    if not incremental_update:
        write_web_metric_tables(scored_long, output)
    record_stage("web_metrics", stage)
    pd.DataFrame(pipeline_timings).to_csv(output / "runtime_pipeline_stages.csv", index=False)
    return manifest
