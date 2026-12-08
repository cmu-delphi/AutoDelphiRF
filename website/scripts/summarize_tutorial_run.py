"""Reduce a completed run of the checked-in example to the small tables the
end-to-end tutorial displays.

The tutorial's model results need R and DelphiRF, which the website build
does not install. Instead, the maintainer runs the example once and commits
the compact summaries written by this script (a few kilobytes) under
``website/data/tutorial/``. The tutorial page reads only those files, and
states the software versions recorded here.

Usage, from the repository root, after installing AutoDelphiRF and DelphiRF:

    autodelphirf run --raw-config examples/my_archive.json
    python website/scripts/summarize_tutorial_run.py \
        autodelphirf_work/readme_example/results website/data/tutorial \
        --command "autodelphirf run --raw-config examples/my_archive.json" \
        --delphirf-ref "cmu-delphi/DelphiRF@refactor-clean (commit <sha>)"
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import platform
import subprocess

import pandas as pd

TAUS = (0.01, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.99)


def r_version() -> str | None:
    try:
        out = subprocess.run(["Rscript", "-e", "cat(R.version.string)"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="completed results directory")
    parser.add_argument("output", type=Path, help="directory for the tutorial tables")
    parser.add_argument("--command", default="autodelphirf run --raw-config examples/my_archive.json",
                        help="command that produced the results, recorded for provenance")
    parser.add_argument("--delphirf-ref", default=None,
                        help="DelphiRF source installed for the run, e.g. "
                             "cmu-delphi/DelphiRF@refactor-clean (commit e78b4e5)")
    parser.add_argument("--example-geo", default="AB")
    parser.add_argument("--example-report-date", default="2021-12-28")
    arguments = parser.parse_args()
    results, output = arguments.results, arguments.output
    output.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(results / "predictions.csv.gz",
                              parse_dates=["cutoff", "reference_date", "report_date",
                                           "target_date"])
    predictions["geo_value"] = predictions.geo_value.astype(str)
    scored = predictions[predictions.genuine_event.astype(bool) & predictions.truth.notna()]

    overall = (scored.groupby("method")
               .agg(cases=("absolute_error", "size"), mean_ae=("absolute_error", "mean"),
                    mean_wis=("wis_reporting", "mean"),
                    mean_ae_working=("absolute_error_working", "mean"))
               .reset_index())
    overall.to_csv(output / "metrics_overall.csv", index=False)

    by_origin = (scored.groupby(["cutoff", "method"])
                 .agg(cases=("absolute_error", "size"), mean_ae=("absolute_error", "mean"),
                      mean_wis=("wis_reporting", "mean"))
                 .reset_index())
    by_origin["cutoff"] = by_origin.cutoff.dt.date
    by_origin.to_csv(output / "metrics_by_origin.csv", index=False)

    by_lag = (scored.groupby(["lag", "method"])
              .agg(cases=("absolute_error", "size"), mean_ae=("absolute_error", "mean"),
                   mean_wis=("wis_reporting", "mean"),
                   mean_ae_working=("absolute_error_working", "mean"))
              .reset_index())
    by_lag.to_csv(output / "metrics_by_lag.csv", index=False)

    by_location = (scored.groupby(["geo_value", "method"])
                   .agg(cases=("absolute_error", "size"), mean_ae=("absolute_error", "mean"),
                        mean_wis=("wis_reporting", "mean"))
                   .reset_index())
    by_location.to_csv(output / "metrics_by_location.csv", index=False)

    quantile_columns = [f"q{tau:g}" for tau in TAUS]
    example = predictions[(predictions.method == "delphirf")
                          & (predictions.geo_value == arguments.example_geo)
                          & (predictions.report_date == pd.Timestamp(arguments.example_report_date))]
    example = example[["geo_value", "reference_date", "report_date", "lag", "provisional_value",
                       "truth", *quantile_columns]].sort_values("reference_date")
    example.to_csv(output / "example_forecast.csv", index=False)

    for name in ("interval_calibration.csv", "bootstrap_pairwise_comparisons.csv",
                 "reassessment_by_age.csv", "quantile_reliability.csv"):
        source = results / name
        if source.is_file():
            pd.read_csv(source).to_csv(output / name, index=False)
    calibration = pd.read_csv(results / "calibration.csv.gz", usecols=["cutoff", "calibration_source"])
    sources = (calibration.groupby("cutoff").calibration_source.value_counts(normalize=True)
               .rename("share").reset_index())
    sources.to_csv(output / "calibration_sources.csv", index=False)
    pools = pd.read_csv(results / "revroute_pool_summary.csv")
    pools[["fold", "cutoff", "represented_tasks", "pool_count", "effective_pool_count",
           "pools_multi_location_pct", "pools_multi_lag_pct", "pools_singleton_pct",
           "threshold", "min_pool_rows"]].to_csv(output / "revroute_pool_summary.csv", index=False)

    manifest = json.loads((results / "run_manifest.json").read_text())
    provenance = manifest.get("delphirf_provenance") or {}
    unresolved = predictions[predictions.truth.isna()]
    record = {
        "generated_on": str(date.today()),
        "command": arguments.command,
        "autodelphirf_version": __import__("autodelphirf").__version__,
        "delphirf_version": provenance.get("package_version"),
        "delphirf_source": arguments.delphirf_ref,
        "delphirf_model_backend": provenance.get("model_backend"),
        "delphirf_taus": provenance.get("taus"),
        "effective_predictors": provenance.get("effective_base_params"),
        "weekday_groups": provenance.get("weekday_groups"),
        "r_version": r_version(),
        "python_version": platform.python_version(),
        "working_scale": manifest.get("working_scale"),
        "methods": manifest.get("methods"),
        "origins": manifest.get("origins"),
        "forecast_cases_per_method": int(predictions.groupby("method").size().iloc[0]),
        "scored_genuine_cases_per_method": int(scored.groupby("method").size().iloc[0]),
        "unresolved_cases_per_method": int(unresolved.groupby("method").size().iloc[0])
        if not unresolved.empty else 0,
        "earliest_unresolved_target_date": (str(unresolved.target_date.min().date())
                                            if not unresolved.empty else None),
        "fit_failure_count": provenance.get("fit_failure_count"),
        "dropped_test_row_count": provenance.get("dropped_test_row_count"),
        "delphirf_fitting_seconds": provenance.get("fitting_seconds_total"),
        "wall_seconds": manifest.get("wall_seconds"),
    }
    (output / "provenance.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"Wrote tutorial tables to {output}")


if __name__ == "__main__":
    main()
