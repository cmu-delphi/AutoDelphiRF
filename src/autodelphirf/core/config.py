"""Dataset configuration contracts shared across workflow stages."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import os

from .defaults import check_recorded_pool_rule
from .settings import (DATASET_SETTINGS, LEGACY_POOL_FIELDS, check_known_fields, default,
                       read_settings)

#: The dataset JSON's fields besides the settings (``core.settings``).
DATASET_FIELDS = ("name", "prepared_dir", "output_dir", "schedule_file", "working_scale",
                  "initial_lag", "model_methods", "comparator_file", "comparator_columns",
                  "comparator_method_column", "comparator_prediction_column", "comparator_methods",
                  "comparator_quantile_template", "method_params", "revision_profile",
                  "reliability_reference_file")


def _working_scale_field(raw: dict) -> str | None:
    """Read DelphiRF's ``working_scale`` from a dataset config."""
    if "value_transform" in raw:
        raise ValueError(
            "dataset config field 'value_transform' was renamed to 'working_scale', with "
            "DelphiRF's values 'log_value' or 'log_ratio'; rename it, or remove it so the "
            "working scale is derived from the prepared triangle")
    scale = raw.get("working_scale")
    if scale is not None and scale not in ("log_value", "log_ratio"):
        raise ValueError(f"working_scale must be 'log_value' or 'log_ratio', got {scale!r}")
    return scale


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    prepared_dir: Path
    output_dir: Path
    schedule_file: str
    # DelphiRF's working scale, "log_value" or "log_ratio". None means "derive
    # from the prepared triangle" (the normal case); a declared value is
    # validated against the derived one, never trusted over it.
    working_scale: str | None
    initial_lag: int | None
    # Independent controls for DelphiRF model fitting and forecast cases.
    genuine_training: bool
    genuine_testing: bool
    model_methods: tuple[str, ...]
    comparator_file: Path | None
    comparator_columns: dict[str, str]
    comparator_method_column: str
    comparator_prediction_column: str
    comparator_methods: dict[str, str]
    # Column template for a comparator that supplies a full predictive
    # distribution, e.g. "q{tau:g}" for columns q0.01 ... q0.99 on the shared
    # quantile grid. Without it an imported method stays point-only, which is
    # the historical behaviour and still the right one for a comparator file
    # that genuinely carries only a median.
    comparator_quantile_template: str | None
    method_params: dict
    # Optional user-specified reporting calendar. When present it OVERRIDES
    # the diagnosis-derived profile; the derived values are still reported so
    # any disagreement is visible.
    revision_profile: dict | None
    # Prospective interval calibration, quantile reliability and PIT of the distribution methods.
    # They are per-row prospective scans over growing completed revision history: fine at a few
    # thousand evaluated cases and prohibitive at a few million (chng issues 1.77M), so a dataset may
    # switch them off. Bootstrap comparisons are not affected.
    calibration_assessment: bool = default("calibration_assessment")
    # Processes for the nine per-quantile pooling runs of one origin, and for
    # the per-quantile DelphiRF fits of one origin. They change runtime, never results.
    revroute_pool_workers: int = default("revroute_pool_workers")
    revroute_fit_cores: int = default("revroute_fit_cores")
    # Rounding step of the quantile_adaptive targets as a fraction of their
    # spread (0: exact). It changes results, so updates keep the first run's.
    revroute_pool_resolution: float = default("revroute_pool_resolution")
    # DelphiRF fits the remaining revision Z* - Z_l with Z_l as a fixed offset
    # (DelphiRF's revision_offset). It changes results.
    delphirf_revision_offset: bool = default("delphirf_revision_offset")
    # Method-specific penalties on DelphiRF's extra predictors ("fixed" or "pivotal"), independent of
    # the offset. Pivotal uses extras_c = 1.1 and clips forecast-time values to the training
    # .5%/99.5% quantiles (resources/fitting_settings.json).
    naive_delphirf_extras_penalty: str = default("naive_delphirf_extras_penalty")
    revroute_delphirf_extras_penalty: str = default("revroute_delphirf_extras_penalty")
    # Run a backtest one origin at a time (pools, DelphiRF fits, predictions), writing each
    # origin's predictions as it finishes. Runtime only: the results are the same.
    backtest_by_origin: bool = default("backtest_by_origin")
    # County mode (core.county_mode): "auto" turns it on for daily data with more than 500 locations;
    # "on"/"off" force it. Runtime and memory only: the results are the same.
    county_mode: str = default("county_mode")
    # With county mode on, run the backtest chunk by chunk (workflow.county_backtest): each origin from a
    # slice of the prepared files, the assessment location chunk by location chunk, so the whole triangle
    # is never in memory. Same results; resumable. False loads the whole triangle as for few locations.
    chunked_backtest: bool = default("chunked_backtest")


def load_dataset_config(path: Path) -> DatasetConfig:
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    base = path.parent
    def resolve(value):
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else (base / p).resolve()
    if "include_genuine_events_only" in raw:
        raise ValueError(
            "include_genuine_events_only has been removed; set genuine_training and "
            "genuine_testing explicitly")
    if "value_transform" in raw:
        _working_scale_field(raw)          # explains the rename
    check_known_fields(raw, DATASET_FIELDS + DATASET_SETTINGS + LEGACY_POOL_FIELDS,
                       f"dataset config {path.name}")
    required = {"name", "prepared_dir", "output_dir", "model_methods"}
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"dataset config missing: {sorted(missing)}")
    # RevRoute always pools by quantile. A file from an earlier version may still record
    # revroute_pool_rule "quantile_adaptive" (and its unused revroute_min_pool_rows); one that
    # ran the removed min_rows rule cannot be continued.
    check_recorded_pool_rule(raw, f"dataset config {path.name}")
    settings = read_settings(raw, DATASET_SETTINGS)
    return DatasetConfig(
        name=raw["name"], prepared_dir=resolve(raw["prepared_dir"]),
        output_dir=resolve(raw["output_dir"]), schedule_file=raw.get("schedule_file", "test_dates.csv"),
        working_scale=_working_scale_field(raw), initial_lag=raw.get("initial_lag"),
        model_methods=tuple(raw["model_methods"]),
        comparator_file=resolve(raw.get("comparator_file")),
        comparator_columns=dict(raw.get("comparator_columns", {})),
        comparator_method_column=raw.get("comparator_method_column", "method"),
        comparator_prediction_column=raw.get("comparator_prediction_column", "prediction"),
        comparator_methods=dict(raw.get("comparator_methods", {})),
        comparator_quantile_template=raw.get("comparator_quantile_template"),
        method_params=dict(raw.get("method_params", {})),
        revision_profile=(dict(raw["revision_profile"]) if raw.get("revision_profile") else None),
        **settings)


def write_resolved_config(config: DatasetConfig, path: Path) -> Path:
    """Write the effective, post-resolution configuration for later assessment.

    Unlike the user-authored dataset JSON, this snapshot includes defaults and
    the value transform derived from the prepared triangle. Paths are relative
    to the snapshot where possible so a complete run directory can be moved.
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    def relative(value):
        if value is None:
            return None
        target = Path(value).resolve()
        try:
            return os.path.relpath(target, path.parent)
        except ValueError:
            return str(target)

    payload = {
        "_generated_by": "autodelphirf run",
        "name": config.name,
        "prepared_dir": relative(config.prepared_dir),
        "output_dir": relative(config.output_dir),
        "schedule_file": config.schedule_file,
        "working_scale": config.working_scale,
        "initial_lag": config.initial_lag,
        "genuine_training": config.genuine_training,
        "genuine_testing": config.genuine_testing,
        "model_methods": list(config.model_methods),
        "comparator_file": relative(config.comparator_file),
        "comparator_columns": config.comparator_columns,
        "comparator_method_column": config.comparator_method_column,
        "comparator_prediction_column": config.comparator_prediction_column,
        "comparator_methods": config.comparator_methods,
        "comparator_quantile_template": config.comparator_quantile_template,
        "method_params": config.method_params,
        # Every other setting, at its effective value (core.settings).
        **{name: getattr(config, name) for name in DATASET_SETTINGS
           if name not in ("genuine_training", "genuine_testing")},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
