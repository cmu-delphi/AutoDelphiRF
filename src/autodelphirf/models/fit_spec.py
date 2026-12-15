"""One structured specification of a DelphiRF fitting call (``resources/train_delphirf.R``).

The normal path (``delphirf_backend.train_delphirf``) and county mode's batched path
(``batched_fit.fit_in_batches``) both render their R invocation from a :class:`FitSpec`: a batch is
the same specification with its own prepared folder, output and :class:`BatchInputs`, so the model
parameters (offset, extras penalties, quantiles, working scale, lag terms, solver, backend, ...) are
defined once and cannot differ between the two paths.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from ..core.quantiles import QUANTILE_TAUS
from ..core.resources import load_resource, resource_path

#: Defaults and allowed values shared with the R driver (``delphirf_settings.R``).
FITTING_SETTINGS = load_resource("fitting_settings.json")
#: The R driver: its entry point and the helper files it sources, in order (all package resources).
TRAINING_R_FILES = ("train_delphirf.R", "prediction_quantiles.R", "delphirf_settings.R",
                    "delphirf_fit_policy.R", "delphirf_data.R", "delphirf_single_fit.R",
                    "delphirf_predictions.R", "delphirf_revroute.R", "delphirf_comparators.R",
                    "delphirf_output.R")


def training_r_source() -> str:
    """The R driver's whole source (entry point and helpers), for inspection."""
    return "\n".join(resource_path(name).read_text() for name in TRAINING_R_FILES)


def _tau_text(tau: float) -> str:
    """A quantile level as written on the R command line ("0.01" -> ".01")."""
    text = f"{tau:g}"
    return text[1:] if text.startswith("0.") else text


@dataclass(frozen=True)
class ModelParameters:
    """The settings that determine a DelphiRF model: identical for every fit of a run."""
    taus: tuple[float, ...] = tuple(float(t) for t in QUANTILE_TAUS)
    value_type: str = "count"
    #: The numerator/denominator pair's denominator (a two-column fraction).
    denom_col: str | None = None
    #: Scale a of the working scale log1p(x / a): a number fixes it; None is adaptive (reset by the R
    #: driver at every origin).
    log1p_scale: float | None = None
    lag_terms: tuple[int, ...] = (7, 14)
    weekday_groups_json: str = "{}"
    genuine_training: bool = True
    genuine_testing: bool = True
    revision_offset: bool = FITTING_SETTINGS["revision_offset"]["default"]
    naive_extras_penalty: str = FITTING_SETTINGS["naive_extras_penalty"]["default"]
    revroute_extras_penalty: str = FITTING_SETTINGS["revroute_extras_penalty"]["default"]
    model_backend: str = FITTING_SETTINGS["model_backend"]["default"]
    lp_solver: str = FITTING_SETTINGS["lp_solver"]["default"]

    @property
    def taus_text(self) -> str:
        """The quantile levels as the R driver and its assembly script read them."""
        return ",".join(_tau_text(t) for t in self.taus)

    def flags(self) -> list[str]:
        flags = ["--value-type", self.value_type,
                 "--lag-terms", ",".join(map(str, self.lag_terms)),
                 "--weekdays-json", self.weekday_groups_json,
                 "--genuine-training", str(self.genuine_training).lower(),
                 "--genuine-testing", str(self.genuine_testing).lower(),
                 "--taus", self.taus_text]
        if self.denom_col:
            flags += ["--denom-col", self.denom_col]
        if self.log1p_scale is not None:
            flags += ["--log1p-scale", repr(float(self.log1p_scale))]
        # Always explicit, so the R driver never falls back on its own default.
        flags += ["--revision-offset", "true" if self.revision_offset else "false",
                  "--naive-extras-penalty", self.naive_extras_penalty,
                  "--revroute-extras-penalty", self.revroute_extras_penalty,
                  "--model-backend", self.model_backend,
                  "--lp-solver", self.lp_solver]
        return flags


@dataclass(frozen=True)
class BatchInputs:
    """A batched fit's inputs (``models.batched_fit``): the fits of this batch, those that may widen to
    their lags, the triangle's constant calendar indicators, where to save the raw fit parts, and
    whether the batch loaded every task."""
    specs: Path
    fallback_ok: Path
    constant_calendar: Path
    raw_parts: Path
    complete: bool

    def flags(self) -> list[str]:
        return ["--batch-specs", str(self.specs), "--fallback-ok", str(self.fallback_ok),
                "--constant-calendar", str(self.constant_calendar),
                "--raw-parts", str(self.raw_parts),
                "--batch-complete", "true" if self.complete else "false"]


@dataclass(frozen=True)
class FitSpec:
    """One ``train_delphirf.R`` invocation."""
    rscript: str
    prepared_dir: Path
    raw_archive: Path
    schedule_path: Path
    output: Path
    reference_col: str
    report_col: str
    geo_col: str
    constant_geo: str
    value_col: str
    methods: tuple[str, ...]
    model: ModelParameters
    model_save_dir: Path
    model_mode: str = "train"
    save_models: bool = True
    revroute_pools: Path | None = None
    fit_cores: int = 1
    issued_forecasts: Path | None = None
    unresolved_only: bool = False
    fold: int | None = None
    latest_fold: int | None = None
    origin_dir: Path | None = None
    #: Every location's releases its adaptive scale is measured from, when the prepared folder holds
    #: only part of each location's history (a batch, or the chunked backtest's slice).
    scale_releases: Path | None = None
    batch: BatchInputs | None = field(default=None)

    def command(self) -> list[str]:
        """The R command line."""
        command = [self.rscript, str(resource_path("train_delphirf.R")),
                   str(self.prepared_dir), str(self.raw_archive), str(self.schedule_path),
                   str(self.output),
                   "--ref-col", self.reference_col, "--report-col", self.report_col,
                   "--geo-col", self.geo_col, "--constant-geo", self.constant_geo,
                   "--value-col", self.value_col, "--methods", ",".join(self.methods),
                   "--model-save-dir", str(self.model_save_dir), "--model-mode", self.model_mode,
                   "--save-models", "true" if self.save_models else "false"]
        command += self.model.flags()
        if self.revroute_pools is not None:
            command += ["--revroute-pools", str(self.revroute_pools),
                        "--fit-cores", str(int(self.fit_cores))]
        if self.issued_forecasts is not None:
            command += ["--issued-forecasts", str(self.issued_forecasts)]
        if self.unresolved_only:
            command += ["--unresolved-only", "true"]
        if self.fold is not None:
            command += ["--fold", str(int(self.fold))]
        if self.latest_fold is not None:
            command += ["--latest-fold", str(int(self.latest_fold))]
        if self.origin_dir is not None:
            command += ["--origin-dir", str(self.origin_dir)]
        if self.scale_releases is not None:
            command += ["--scale-releases", str(self.scale_releases)]
        if self.batch is not None:
            command += self.batch.flags()
        return command

    def for_batch(self, prepared_dir: Path, output: Path, batch: BatchInputs) -> "FitSpec":
        """The same fitting call for one batch: its own prepared rows, output and batch inputs; every
        model parameter unchanged."""
        return replace(self, prepared_dir=Path(prepared_dir), output=Path(output), batch=batch)


__all__ = ["BatchInputs", "FITTING_SETTINGS", "FitSpec", "ModelParameters", "TRAINING_R_FILES",
           "training_r_source"]
