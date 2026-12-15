"""Assessment of issued forecasts: scoring tables, calibration, PIT, bootstrap comparisons,
forecast reassessment and web metrics, and the files they are written to.

No model fitting or preparation happens here; it reads the standardized long predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.config import DatasetConfig
from ..core.defaults import EVALUATION_DEFAULTS
from ..core.io import read_pool_assignments
from ..core.quantiles import QUANTILE_TAUS
from ..post_assessment.inference import (bootstrap, bootstrap_from_differences,
                                         primary_comparison_pairs)
from ..post_assessment.reliability import (add_interval_columns, pit_diagnostics,
                                           LEVELS,
                                           prospective_calibration,
                                           prospective_quantile_mapping)
from .case_construction import genuine_event_rows

# Methods that issue predictive quantiles. Point-only comparators never get
# invented distributions or WIS. Only these are
# eligible for interval calibration and the risk-score/alert layer.
DISTRIBUTION_METHODS = {"delphirf", "naive_delphirf", "global_delphirf"}

# Fixed registry-name -> comparison-role mapping for clustered bootstrap
# comparisons. A dataset that
# configures fewer model methods simply gets fewer pairs;
# nothing here requires every method to be present.
BOOTSTRAP_ROLE_BY_METHOD = {
    "baseline_null": "null", "naive_delphirf": "naive",
    "delphirf": "candidate",
    "global_delphirf": "global",
}


def run_reliability_and_calibration(long: pd.DataFrame, config: DatasetConfig,
                                    pool_assignments: pd.DataFrame | None = None,
                                    mode: str = "full") -> dict[str, pd.DataFrame]:
    """Interval calibration from completed revisions, PIT diagnostics, bootstrap CIs.

    Full assessment produces calibration, quantile reliability and
    episode-clustered bootstrap comparisons. PIT and recalibration can also
    be requested independently from frozen forecasts.
    """
    if mode not in {"full", "pit", "recalibration"}:
        raise ValueError("mode must be 'full', 'pit', or 'recalibration'")
    eligible = set(DISTRIBUTION_METHODS)
    if config.comparator_quantile_template:
        eligible |= set(config.comparator_methods)
    distribution_methods = ([m for m in config.model_methods if m in eligible]
                            if config.calibration_assessment else [])
    if mode == "pit":
        base = long[long.method.isin(distribution_methods)].copy()
        if "model_available" in base:
            base = base[base.model_available]
        if "has_distribution" in base:
            base = base[base.has_distribution]
        quantile_reliability, pit = pit_diagnostics({"base": base})
        empty = pd.DataFrame()
        return {"calibration": empty, "calibration_variants": empty,
                "calibration_comparison": empty,
                "quantile_reliability": quantile_reliability, "pit_diagnostics": pit,
                "interval_calibration": empty, "bootstrap": empty}
    calibration = (prospective_calibration(long, distribution_methods,
                                            working_scale=config.working_scale) if distribution_methods
                  else long.iloc[:0].copy())
    if not calibration.empty:
        calibration["calibration_strategy"] = "endpoint"
    mapped_frames = []
    for strategy in ("location_lag", "pool"):
        if strategy == "pool" and (pool_assignments is None or pool_assignments.empty):
            continue
        mapped_frames.append(prospective_quantile_mapping(
            long, distribution_methods, strategy=strategy,
            pool_assignments=pool_assignments, working_scale=config.working_scale))
    calibration_variants = (pd.concat([frame for frame in mapped_frames if not frame.empty],
                                      ignore_index=True)
                            if any(not frame.empty for frame in mapped_frames)
                            else long.iloc[:0].copy())
    if not calibration.empty:
        base_intervals = add_interval_columns(calibration, LEVELS, prefix="")
        calibrated_source = calibration.drop(columns=[f"q{tau:g}" for tau in QUANTILE_TAUS]).rename(
            columns={f"cal_q{tau:g}": f"q{tau:g}" for tau in QUANTILE_TAUS})
        calibrated_intervals = add_interval_columns(calibrated_source, LEVELS, prefix="")
        interval_rows = []
        for level in LEVELS:
            for status, frame in (("base", base_intervals), ("calibrated", calibrated_intervals)):
                wis_column = "cal_wis_reporting" if status == "calibrated" else "wis_reporting"
                for method, group in frame.groupby("method", observed=True):
                    interval_rows.append({
                        "method": method, "status": status, "nominal": level / 100, "n": len(group),
                        "coverage": group[f"coverage_{level}"].mean(),
                        "coverage_error": group[f"coverage_{level}"].mean() - level / 100,
                        "mean_width": group[f"width_{level}"].mean(),
                        "median_width": group[f"width_{level}"].median(),
                        "lower_miss": group[f"lower_miss_{level}"].mean(),
                        "upper_miss": group[f"upper_miss_{level}"].mean(),
                        "mean_wis": group[wis_column].mean() if wis_column in group else np.nan,
                        "median_wis": group[wis_column].median() if wis_column in group else np.nan})
        interval_calibration = pd.DataFrame(interval_rows)
    else:
        interval_calibration = pd.DataFrame(columns=["method", "status", "nominal", "n", "coverage",
                                                      "coverage_error", "mean_width", "median_width",
                                                      "lower_miss", "upper_miss", "mean_wis", "median_wis"])
    comparison_rows = []
    calibration_sets = {"base": calibration, "endpoint": calibration}
    if not calibration_variants.empty:
        for strategy, frame in calibration_variants.groupby("calibration_strategy", observed=True):
            calibration_sets[strategy] = frame
    for strategy, frame in calibration_sets.items():
        if frame.empty:
            continue
        source = (frame if strategy == "base" else
                  frame.drop(columns=[f"q{tau:g}" for tau in QUANTILE_TAUS]).rename(
                      columns={f"cal_q{tau:g}": f"q{tau:g}" for tau in QUANTILE_TAUS}))
        measured = add_interval_columns(source, LEVELS)
        wis_column = "wis_reporting" if strategy == "base" else "cal_wis_reporting"
        for method, group in measured.groupby("method", observed=True):
            for level in LEVELS:
                comparison_rows.append({
                    "strategy": strategy, "method": method, "nominal": level / 100,
                    "n": len(group), "coverage": group[f"coverage_{level}"].mean(),
                    "coverage_error": group[f"coverage_{level}"].mean() - level / 100,
                    "mean_width": group[f"width_{level}"].mean(),
                    "median_width": group[f"width_{level}"].median(),
                    "lower_miss": group[f"lower_miss_{level}"].mean(),
                    "upper_miss": group[f"upper_miss_{level}"].mean(),
                    "mean_wis": group[wis_column].mean()})
    calibration_comparison = pd.DataFrame(comparison_rows)
    quantile_reliability, pit = pit_diagnostics(calibration_sets)
    if mode == "recalibration":
        empty = pd.DataFrame()
        return {"calibration": calibration, "calibration_variants": calibration_variants,
                "calibration_comparison": calibration_comparison,
                "quantile_reliability": quantile_reliability, "pit_diagnostics": pit,
                "interval_calibration": interval_calibration, "bootstrap": empty}
    bootstrap_rows = method_comparison_bootstrap(long, config)
    return {"calibration": calibration, "calibration_variants": calibration_variants,
            "calibration_comparison": calibration_comparison,
            "quantile_reliability": quantile_reliability, "pit_diagnostics": pit,
            "interval_calibration": interval_calibration,
            "bootstrap": bootstrap_rows}


def bootstrap_comparisons(config: DatasetConfig) -> tuple[list, list, list]:
    """The method comparison bootstrap's point pairs, distribution pairs, and subsets
    ``(name, largest lag or None)``."""
    methods_present = {role: name for name, role in BOOTSTRAP_ROLE_BY_METHOD.items()
                       if name in config.model_methods}
    point_pairs, distribution_pairs = primary_comparison_pairs(methods_present)
    early_max = EVALUATION_DEFAULTS.get("early_lag_max", 14)
    return point_pairs, distribution_pairs, [("overall", None), ("early", early_max)]


def method_comparison_bootstrap(long: pd.DataFrame, config: DatasetConfig, *,
                                differences=None) -> pd.DataFrame:
    """Episode-clustered bootstrap comparisons of the prediction layers (overall and early lags).

    ``differences(subset, metric, left, right)``, when given, supplies the per-case differences
    (``inference.pair_differences``) instead of ``long``: the chunked backtest assembles them from
    location chunks."""
    point_pairs, distribution_pairs, subsets = bootstrap_comparisons(config)
    if not (point_pairs or distribution_pairs):
        return pd.DataFrame(columns=["subset", "comparison", "metric", "estimate", "ci_low",
                                     "ci_high", "improvement_probability", "episodes"])
    frames = []
    for subset, max_lag in subsets:
        if differences is None:
            data = long if max_lag is None else long[long.lag <= max_lag]
            frames.append(bootstrap(data, subset, point_pairs, distribution_pairs))
        else:
            frames.append(bootstrap_from_differences(
                lambda metric, left, right, subset=subset: differences(subset, metric, left, right),
                subset, point_pairs, distribution_pairs))
    return pd.concat(frames, ignore_index=True)


CALIBRATION_OUTPUTS = ("calibration", "calibration_variants", "calibration_comparison",
                       "interval_calibration")
PIT_OUTPUTS = ("quantile_reliability", "pit_diagnostics")


def run_post_assessment(long: pd.DataFrame, config: DatasetConfig, *,
                        pool_assignments: pd.DataFrame | None = None,
                        calibration: bool = False, pit: bool = False) -> dict[str, pd.DataFrame]:
    """Post-assessment tables of a full run; calibration and PIT only when requested.

    The method comparison bootstrap is always computed. Prospective calibration
    (endpoint and quantile mapping) and the PIT diagnostics are optional and off
    by default: on long daily archives the prospective calibration re-derives
    every location-lag stratum on every issue date and dominates the run time.
    Outputs that were not requested are returned empty and not written.
    """
    empty = pd.DataFrame()
    if calibration:
        outputs = run_reliability_and_calibration(long, config, pool_assignments=pool_assignments)
    else:
        outputs = {name: empty for name in CALIBRATION_OUTPUTS + PIT_OUTPUTS}
        if pit:
            pit_only = run_reliability_and_calibration(long, config, mode="pit")
            outputs.update({name: pit_only[name] for name in PIT_OUTPUTS})
        outputs["bootstrap"] = method_comparison_bootstrap(long, config)
    if not pit:
        outputs.update({name: empty for name in PIT_OUTPUTS})
    return outputs


def forecast_time_assessment(history: pd.DataFrame, newly_issued: pd.DataFrame,
                             config: DatasetConfig,
                             pool_assignments: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Attach prospective calibration and PIT diagnostics only to new forecasts.

    Accuracy and coverage fields remain unavailable until a later archive
    exposes the target. Historical ledger rows supply only the
    information that would have been observable at the new forecast cutoff.
    """
    assessment_history = genuine_event_rows(history)
    assessment_new = genuine_event_rows(newly_issued)
    if assessment_new.empty:
        empty = newly_issued.iloc[:0].copy()
        return {"calibration": empty, "calibration_variants": empty.copy(),
                "quantile_reliability": empty.copy(), "pit_diagnostics": empty.copy()}
    eligible = set(DISTRIBUTION_METHODS)
    if config.comparator_quantile_template:
        eligible |= set(config.comparator_methods)
    methods = ([method for method in config.model_methods if method in eligible]
               if config.calibration_assessment else [])
    calibrated = (prospective_calibration(
        assessment_history, methods, working_scale=config.working_scale) if methods
                  else assessment_new.iloc[:0].copy())
    if not calibrated.empty:
        calibrated["calibration_strategy"] = "endpoint"
    variants = []
    for strategy in ("location_lag", "pool"):
        if strategy == "pool" and (pool_assignments is None or pool_assignments.empty):
            continue
        variants.append(prospective_quantile_mapping(
            assessment_history, methods, strategy=strategy, pool_assignments=pool_assignments,
            working_scale=config.working_scale))
    variants = (pd.concat([frame for frame in variants if not frame.empty], ignore_index=True)
                if any(not frame.empty for frame in variants) else assessment_new.iloc[:0].copy())
    identity = ["method", "cutoff", "geo_value", "reference_date",
                "report_date", "target_date", "lag"]
    wanted = assessment_new[identity].drop_duplicates()
    def select(frame):
        if frame.empty:
            return frame
        selected = frame.merge(wanted.assign(_new=True), on=identity, how="inner")
        return selected.drop(columns="_new")
    diagnostic_sets = {"base": calibrated, "endpoint": calibrated}
    if not variants.empty:
        for strategy, frame in variants.groupby("calibration_strategy", observed=True):
            diagnostic_sets[strategy] = frame
    quantile_reliability, pit = pit_diagnostics(diagnostic_sets)
    calibrated, variants = select(calibrated), select(variants)
    return {"calibration": calibrated, "calibration_variants": variants,
            "quantile_reliability": quantile_reliability, "pit_diagnostics": pit}


def assess_forecasts(long: pd.DataFrame, scored_long: pd.DataFrame, config: DatasetConfig,
                     output: Path, *, incremental_update: bool, calibration: bool,
                     pit: bool) -> dict[str, pd.DataFrame]:
    """The assessment tables of a run.

    A full run assesses the genuine scored forecasts (``run_post_assessment``). An update assesses
    only its newly issued forecasts against the forecast ledger, which must already hold them;
    its prospective calibration and PIT are optional (off by default), and its reassessment
    (``write_forecast_reassessment``) always runs.
    """
    from .operational import read_forecast_ledger
    if incremental_update:
        combined_ledger = read_forecast_ledger(output)
        pool_assignments = read_pool_assignments(output)
        empty = pd.DataFrame()
        outputs = {name: empty for name in CALIBRATION_OUTPUTS + PIT_OUTPUTS + ("bootstrap",)}
        if calibration or pit:
            forecast_outputs = forecast_time_assessment(
                combined_ledger, long, config, pool_assignments=pool_assignments)
            if calibration:
                outputs["calibration"] = forecast_outputs["calibration"]
                outputs["calibration_variants"] = forecast_outputs["calibration_variants"]
            if pit:
                outputs["quantile_reliability"] = forecast_outputs["quantile_reliability"]
                outputs["pit_diagnostics"] = forecast_outputs["pit_diagnostics"]
        return outputs
    pool_assignments = read_pool_assignments(output)
    # Calibration and PIT describe model-issued forecasts, not values that
    # were merely carried forward. Web score tables use the complete
    # scored population.
    return run_post_assessment(genuine_event_rows(scored_long), config,
                               pool_assignments=pool_assignments, calibration=calibration, pit=pit)


def write_forecast_reassessment(output: Path, ledger: pd.DataFrame | None = None) -> dict | None:
    """Reassess every ledger forecast (``ledger``, else the one in ``output``) against the targets
    known now (``post_assessment.reassessment``)."""
    from ..post_assessment.reassessment import write_reassessment
    from .operational import read_forecast_ledger
    return write_reassessment(read_forecast_ledger(output) if ledger is None else ledger, output)


def write_assessment_tables(outputs: dict[str, pd.DataFrame], output: Path, *, calibration: bool,
                            pit: bool, incremental_update: bool, new_forecast_rows: int,
                            truth_update: dict | None) -> None:
    """Write the requested assessment tables; remove those not requested this time."""
    # A table that was not requested this time is removed rather than left over
    # from an earlier run, as the earlier behaviour of always rewriting them did.
    stale = ((() if calibration else ("calibration.csv.gz", "calibration_variants.csv.gz"))
             + (() if calibration or incremental_update else
                ("interval_calibration.csv", "calibration_strategy_comparison.csv"))
             + (() if pit else ("quantile_reliability.csv", "pit_diagnostics.csv.gz")))
    for name in stale:
        (output / name).unlink(missing_ok=True)
    if not incremental_update:
        outputs["bootstrap"].to_csv(output / "bootstrap_pairwise_comparisons.csv", index=False)
    if calibration:
        outputs["calibration"].to_csv(output / "calibration.csv.gz", index=False,
                                      compression="gzip")
        outputs["calibration_variants"].to_csv(
            output / "calibration_variants.csv.gz", index=False, compression="gzip")
        if not incremental_update:
            outputs["interval_calibration"].to_csv(output / "interval_calibration.csv", index=False)
            outputs["calibration_comparison"].to_csv(
                output / "calibration_strategy_comparison.csv", index=False)
    if pit:
        outputs["quantile_reliability"].to_csv(output / "quantile_reliability.csv", index=False)
        outputs["pit_diagnostics"].to_csv(
            output / "pit_diagnostics.csv.gz", index=False, compression="gzip")
    if incremental_update:
        (output / "forecast_assessment_status.json").write_text(json.dumps({
            "scope": "newly issued unresolved forecasts only",
            "new_forecast_rows": new_forecast_rows,
            "calibrated_forecast_rows": (len(outputs["calibration"]) if calibration else None),
            "realized_scores": "pending until target values become observable",
            "truth_rows_resolved_this_update": truth_update["resolved_rows"],
            "truth_rows_corrected_this_update": truth_update["corrected_rows"],
            "truth_rows_withheld_until_target_date": truth_update["withheld_rows"],
        }, indent=2) + "\n")


def write_web_metric_tables(scored_long: pd.DataFrame, output: Path) -> None:
    """The web application's score tables of a full run (every scored case)."""
    from ..post_assessment.web_metrics import write_web_metrics
    write_web_metrics(scored_long, output)
