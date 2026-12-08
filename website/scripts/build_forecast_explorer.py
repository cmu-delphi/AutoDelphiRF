"""Write the data behind the interactive homepage figure.

The figure steps through every forecast that the primary method
(RevRoute-DelphiRF, ``delphirf``) issued for one location in a completed run.
This script reduces that run's ``predictions.csv.gz`` to a compact JSON file:

* ``issues``: for each report date on which forecasts were issued, one row per reporting lag with the
  provisional value and the forecast quantiles;
* ``targets``: the value at the target lag of each reference date, stored once
  (it does not depend on the report date);
* ``reassessment_by_age``: the run's ``reassessment_by_age.csv`` (flag
  precision, false omission rate, and sensitivity by days since issue, with
  bootstrap intervals);
* provenance fields recorded with the run.

Values of a fraction are written in percent, counts in reporting units, rounded
to 4 decimals. The run is configured by ``website/data/explorer/run_config.json``.
From the repository root, with AutoDelphiRF and DelphiRF installed:

    autodelphirf run --raw-config website/data/explorer/run_config.json
    python website/scripts/build_forecast_explorer.py \
        autodelphirf_work/explorer/results website/data/explorer/forecasts.json \
        --geo synthetic --unit percent --delphirf-ref "cmu-delphi/DelphiRF@refactor-clean (commit <sha>)"
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

import pandas as pd

QUANTILES = ("q0.025", "q0.1", "q0.25", "q0.5", "q0.75", "q0.9", "q0.975")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="completed results directory")
    parser.add_argument("output", type=Path, help="JSON file to write")
    parser.add_argument("--geo", default="synthetic", help="location to include (default: synthetic)")
    parser.add_argument("--method", default="delphirf")
    parser.add_argument("--unit", choices=("auto", "percent", "count"), default="auto",
                        help="auto: percent (x100) for numerator/denominator fractions, otherwise "
                             "reporting units; percent: values are already percentages")
    parser.add_argument("--delphirf-ref", default=None,
                        help="DelphiRF source installed for the run, recorded for provenance")
    arguments = parser.parse_args()

    manifest = json.loads((arguments.results / "run_manifest.json").read_text())
    if arguments.unit == "auto":
        ratio = manifest.get("working_scale") == "log_ratio"
        scale, unit = (100.0, "percent") if ratio else (1.0, "count")
    else:
        scale, unit = 1.0, arguments.unit
    predictions = pd.read_csv(arguments.results / "predictions.csv.gz",
                              parse_dates=["cutoff", "reference_date", "report_date",
                                           "target_date"])
    predictions["geo_value"] = predictions.geo_value.astype(str)
    rows = predictions[(predictions.method == arguments.method)
                       & (predictions.geo_value == arguments.geo)].copy()
    if rows.empty:
        raise SystemExit(f"no {arguments.method} forecasts for location {arguments.geo}")
    values = ["provisional_value", "truth", *QUANTILES]
    rows[values] = (rows[values] * scale).round(4)

    issues = []
    for report_date, group in rows.sort_values(["report_date", "lag"]).groupby("report_date"):
        issues.append({
            "date": report_date.strftime("%Y-%m-%d"),
            "rows": group[["lag", "provisional_value", *QUANTILES]].values.tolist(),
        })
    targets = (rows.dropna(subset=["truth"]).drop_duplicates("reference_date")
                .sort_values("reference_date"))
    by_age = pd.read_csv(arguments.results / "reassessment_by_age.csv")
    by_age_fields = ["age", "n", "base", "flag_rate", "precision", "prec_lo", "prec_hi",
                     "false_omission", "for_lo", "for_hi", "sensitivity", "sens_lo", "sens_hi",
                     "lead"]
    payload = {
        "geo": arguments.geo,
        "method": arguments.method,
        "unit": unit,
        "target_lag": int((rows.target_date - rows.reference_date).dt.days.iloc[0]),
        "row_fields": ["lag", "provisional_value", *QUANTILES],
        "issues": issues,
        "targets": [[d.strftime("%Y-%m-%d"), v]
                    for d, v in zip(targets.reference_date, targets.truth)],
        "reassessment_by_age": {
            "fields": by_age_fields,
            "rows": by_age[by_age_fields].round(4).values.tolist(),
        },
        "provenance": {
            "generated_on": str(date.today()),
            "autodelphirf_version": __import__("autodelphirf").__version__,
            "delphirf_version": (manifest.get("delphirf_provenance") or {}).get("package_version"),
            "delphirf_source": arguments.delphirf_ref,
            "origins": sorted(rows.cutoff.dt.strftime("%Y-%m-%d").unique().tolist()),
            "forecast_cases": int(len(rows)),
        },
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"Wrote {len(issues)} report dates and {len(targets)} target values to {arguments.output}")


if __name__ == "__main__":
    main()
