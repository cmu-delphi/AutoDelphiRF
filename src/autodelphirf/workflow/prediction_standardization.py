"""Method predictions -> the standard long prediction table.

Wide per-method columns (point, quantiles, paired working-scale columns, comparator imports) become
one long row per method and case on both the reporting and the working scale, with model
availability and scores. The working scale is DelphiRF's log1p(x / a), with each row's a in its
log1p_scale column; a triangle without that column is refused (check_scaled).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..comparators.schema import validate_comparator_file
from ..core.config import DatasetConfig
from ..core.defaults import to_reporting_scale
from ..core.io import read_csv
from ..core.log_scale import is_scaled
from ..core.quantiles import QUANTILE_TAUS
from ..core.registry import LAYER_COLUMNS, PREDICTION_LAYERS, point_layer
from ..models.registry import DELPHIRF_METHODS
from ..post_assessment.scoring import wis
from .case_construction import KEYS

# Wide-frame column carrying each layer's "was a model actually fitted" flag.
# A layer with no entry here is always available (Null and any imported
# point comparator), so a missing flag must never be read as unavailable.
AVAILABILITY_FIELD = {}

def check_scaled(prepared: pd.DataFrame, config: DatasetConfig) -> None:
    """Require a triangle on DelphiRF's working scale log1p(x / a).

    Such a triangle records each row's ``a`` in a ``log1p_scale`` column. One
    prepared by an older DelphiRF has none and must be prepared again.
    """
    if not is_scaled(prepared):
        raise ValueError(
            f"dataset '{config.name}' has a prepared triangle without a log1p_scale column: it "
            "was built by an older DelphiRF (log(x + 1) or log(num + 1) - log(denom + 1)), "
            "which is no longer supported. Prepare it again.")


AUDIT_PASSTHROUGH = ("weight_fallback",
                     "effective_donor_count", "cold_start", "point_ess",
                     "max_normalized_donor_weight", "mean_curve_distance",
                     "mean_stage_distance", "revision_state_active")


def _method_rows(wide: pd.DataFrame, method: str, point: np.ndarray, quantiles: np.ndarray,
                 config: DatasetConfig, *, point_raw: np.ndarray | None = None,
                 quantiles_raw: np.ndarray | None = None) -> pd.DataFrame:
    """One method's standardized long rows, built as columns rather than dicts.

    ``point`` is the working-scale point prediction per case and ``quantiles``
    is ``(n_cases, len(QUANTILE_TAUS))``, NaN where the method issues no
    distribution. Every requested method-case combination is retained. A
    method that could not fit or predict has ``model_available=False`` and
    missing prediction, quantile, and score fields.
    """
    frame = wide
    if "log1p_scale" not in frame:
        raise ValueError(f"dataset '{config.name}': cases carry no log1p_scale column, so "
                         "predictions cannot be returned from log1p(x / a)")
    log1p_scale = frame["log1p_scale"].to_numpy(float)
    # DelphiRF's bound on reporting-scale values: 1 for a two-column fraction, none
    # (NaN) for one value column, whatever it measures.
    upper_bound = (pd.to_numeric(frame["upper_bound"], errors="coerce").to_numpy(float)
                   if "upper_bound" in frame else None)

    def reporting(values, rows=slice(None)):
        return to_reporting_scale(values, log1p_scale[rows],
                                  None if upper_bound is None else upper_bound[rows])

    def bounded(values):
        """Reporting-scale values (DelphiRF's own, supplied as they are) within the same constraints
        as an inverse here: never negative, and at most each row's upper bound."""
        values = np.maximum(np.asarray(values, float), 0.0)
        if upper_bound is not None:
            bound = upper_bound if values.ndim == 1 else upper_bound[:, None]
            values = np.where(np.isnan(bound), values, np.minimum(values, bound))
        return values

    truth_working = frame["truth"].to_numpy(float)
    truth_raw = reporting(truth_working)
    point_raw = reporting(point) if point_raw is None else bounded(point_raw)
    # A row keeps its untransformed quantiles unless every one of them is
    # finite, matching the per-case rule: a partial distribution is not
    # back-transformed into a reportable one.
    complete = np.isfinite(quantiles).all(axis=1)
    if quantiles_raw is None:
        quantiles_raw = quantiles.copy()
        if complete.any():
            quantiles_raw[complete] = reporting(quantiles[complete], complete)
    else:
        quantiles_raw = bounded(quantiles_raw)
    has_distribution = np.isfinite(quantiles_raw).all(axis=1)
    null_working = (frame["Null"].to_numpy(float) if "Null" in frame else truth_working)
    provisional = reporting(null_working)
    out = {key: (frame[key].to_numpy() if key in frame else None) for key in KEYS}
    out["genuine_event"] = frame["genuine_event"].to_numpy() if "genuine_event" in frame else None
    # Each row's scale and bound travel with it to calibration and the ledger.
    out["log1p_scale"] = log1p_scale
    out["upper_bound"] = (upper_bound if upper_bound is not None
                          else np.full(len(frame), np.nan))
    out.update(dataset=config.name, prediction_scale="reporting", method=method, truth=truth_raw, prediction=point_raw,
               absolute_error=np.abs(truth_raw - point_raw), has_distribution=has_distribution)
    # Working-scale companions. Evaluation is reported on BOTH scales: the
    # original reporting scale (primary) and the model's own working scale.
    # They rank methods differently whenever errors scale with level -- raw AE
    # is dominated by high-volume locations, working-scale AE weights locations
    # roughly equally -- so neither alone is the whole picture. Taken from the
    # untransformed inputs directly, so these are exact rather than a
    # back-transformation.
    out["truth_working"] = truth_working
    out["prediction_working"] = point
    out["absolute_error_working"] = np.abs(truth_working - point)
    # Convert the log-scale prediction/target difference into a percentage.
    # For log1p(x / a) models this is the relative difference between x + a,
    # which remains defined when the target is zero; for log fraction models it
    # is the ordinary prediction/target ratio.
    relative_point = 100 * np.expm1(point - truth_working)
    out["relative_error_pct"] = np.abs(relative_point)
    out["provisional_value"] = provisional
    out["true_remaining_revision"] = truth_raw - provisional
    out["predicted_remaining_revision"] = point_raw - provisional
    availability = AVAILABILITY_FIELD.get(method)
    fitted = np.isfinite(point)
    out["model_available"] = (frame[availability].fillna(False).to_numpy(bool) & fitted
                              if availability and availability in frame else fitted)
    for index, tau in enumerate(QUANTILE_TAUS):
        out[f"q{tau:g}"] = quantiles_raw[:, index]
        out[f"q{tau:g}_working"] = quantiles[:, index]
    scored = np.full(len(frame), np.nan)
    scored_relative = np.full(len(frame), np.nan)
    if has_distribution.any():
        scored[has_distribution] = wis(quantiles_raw[has_distribution], truth_raw[has_distribution])
        relative_quantiles = 100 * np.expm1(
            quantiles[has_distribution] - truth_working[has_distribution, None])
        scored_relative[has_distribution] = wis(
            relative_quantiles, np.zeros(has_distribution.sum()))
    # Evaluate every strategy on the original reporting scale. The scoring
    # function remains DelphiRF/evalcast's twice-mean-pinball definition.
    out["wis_reporting"] = scored
    out["relative_wis_pct"] = scored_relative
    for field in AUDIT_PASSTHROUGH:
        if field in frame:
            out[field] = frame[field].to_numpy()
    return pd.DataFrame(out)


def standardize_predictions(wide: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
    """Convert method-specific columns into one stable, long prediction schema."""
    adapters = dict(PREDICTION_LAYERS)
    adapters.update({name: point_layer(column) for name, column in config.comparator_columns.items()})
    adapters.update({name: point_layer(name) for name in config.comparator_methods})
    unknown = set(config.model_methods).difference(adapters)
    if unknown:
        raise ValueError(f"unregistered prediction layers: {sorted(unknown)}")
    # Point-only imported comparators read one column and have no quantiles.
    columns = dict(LAYER_COLUMNS)
    columns.update({name: (column, None) for name, column in config.comparator_columns.items()})
    quantile_template = ("{name}_tau{{tau:g}}" if config.comparator_quantile_template else None)
    columns.update({name: (name, quantile_template.format(name=name) if quantile_template else None)
                    for name in config.comparator_methods})
    frames = []
    for method in config.model_methods:
        template = columns.get(method)
        if template is not None and template[0] in wide:
            point_column, tau_template = template
            point = wide[point_column].to_numpy(float)
            if tau_template is None:
                # Treat the carry-forward baseline as a degenerate distribution for
                # which reporting-scale WIS equals absolute error. Other
                # point-only imported methods remain ineligible for WIS.
                quantiles = (np.repeat(point[:, None], len(QUANTILE_TAUS), axis=1)
                             if method in {"baseline_null", "null"}
                             else np.full((len(wide), len(QUANTILE_TAUS)), np.nan))
            else:
                quantiles = np.column_stack([wide[tau_template.format(tau=tau)].to_numpy(float)
                                             for tau in QUANTILE_TAUS])
            point_raw = quantiles_raw = None
            working_point_column = f"{point_column}_working"
            if method in DELPHIRF_METHODS and working_point_column not in wide:
                raise ValueError(
                    f"DelphiRF method '{method}' supplied no paired working-scale prediction; "
                    "install the current DelphiRF package and regenerate the model output")
            if working_point_column in wide:
                # Paired columns mean the producing model already performed
                # its own inverse transformation. The unsuffixed columns are
                # reporting-scale values; the suffixed columns are the exact
                # model-scale values used for scoring and calibration.
                point_raw = point
                point = wide[working_point_column].to_numpy(float)
                if tau_template is not None:
                    raw_quantiles = quantiles
                    working_columns = [f"{tau_template.format(tau=tau)}_working"
                                       for tau in QUANTILE_TAUS]
                    if not all(column in wide for column in working_columns):
                        raise ValueError(
                            f"method '{method}' has raw predictions but incomplete "
                            "working-scale quantiles")
                    quantiles = np.column_stack(
                        [wide[column].to_numpy(float) for column in working_columns])
                    quantiles_raw = raw_quantiles
        else:
            # A custom layer registered through ``register_prediction_layer``
            # with no column template still works, one row at a time.
            extracted = [adapters[method](row, QUANTILE_TAUS) for row in wide.to_dict("records")]
            point = np.array([float(x[0]) for x in extracted])
            quantiles = np.vstack([np.asarray(x[1], float) for x in extracted])
            point_raw = quantiles_raw = None
        frames.append(_method_rows(wide, method, point, quantiles, config,
                                   point_raw=point_raw, quantiles_raw=quantiles_raw))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def merge_comparator_predictions(wide: pd.DataFrame, config: DatasetConfig, *,
                                 allow_empty_comparator: bool = False) -> pd.DataFrame:
    """Join the comparator file's predictions (the DelphiRF methods' output, or imported
    comparators) onto the cases, each method under its own column namespace."""
    comparator = read_csv(config.comparator_file)
    if not (allow_empty_comparator and comparator.empty):
        validate_comparator_file(config.comparator_file, config.comparator_method_column,
                                 config.comparator_prediction_column,
                                 config.comparator_methods, config.comparator_columns)
    for column in ("cutoff", "reference_date", "report_date", "target_date"):
        if column in comparator:
            comparator[column] = pd.to_datetime(comparator[column])
    merge_keys = [key for key in KEYS if key in comparator]
    template = config.comparator_quantile_template
    for output_name, source_name in config.comparator_methods.items():
        selected = comparator[comparator[config.comparator_method_column].eq(source_name)]
        wanted = {config.comparator_prediction_column: output_name}
        # DelphiRF owns the inverse transformation and emits both scales.
        # Keep the paired working-scale columns alongside the public raw
        # predictions; AutoDelphiRF must not reconstruct model outputs.
        if "prediction_working" in selected.columns:
            wanted["prediction_working"] = f"{output_name}_working"
        if template:
            # Rename the file's quantile columns into this method's own
            # namespace so several comparators can each carry a full
            # distribution without colliding.
            missing = [template.format(tau=tau) for tau in QUANTILE_TAUS
                       if template.format(tau=tau) not in selected.columns]
            if missing:
                raise ValueError(
                    f"comparator '{source_name}' declares comparator_quantile_template "
                    f"{template!r} but is missing {missing}")
            wanted.update({template.format(tau=tau): f"{output_name}_tau{tau:g}"
                           for tau in QUANTILE_TAUS})
            working_quantiles = {
                f"{template.format(tau=tau)}_working":
                f"{output_name}_tau{tau:g}_working"
                for tau in QUANTILE_TAUS
            }
            present_working = {source: destination
                               for source, destination in working_quantiles.items()
                               if source in selected.columns}
            if present_working and len(present_working) != len(working_quantiles):
                raise ValueError(
                    f"comparator '{source_name}' has an incomplete set of working-scale "
                    "quantile columns")
            wanted.update(present_working)
        values = selected[merge_keys + list(wanted)].rename(columns=wanted)
        # Each method keeps its own availability pattern. Taking an inner
        # intersection here would let one failed method erase valid
        # predictions from every other method for that case.
        wide = wide.merge(values, on=merge_keys, how="left", validate="one_to_one")
    needed = list(config.comparator_columns.values())
    if needed:
        values = comparator[merge_keys + needed].drop_duplicates()
        wide = wide.merge(values, on=merge_keys, how="left", validate="one_to_one")
    return wide
