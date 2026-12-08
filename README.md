# AutoDelphiRF

**Automated probabilistic revision forecasting for public health surveillance.**
Developed by the [Delphi Research Group](https://delphi.cmu.edu/) at Carnegie Mellon University.

📖 **Documentation: <https://cmu-delphi.github.io/AutoDelphiRF/>**
([Get started](https://cmu-delphi.github.io/AutoDelphiRF/get-started/) ·
[Tutorials](https://cmu-delphi.github.io/AutoDelphiRF/tutorials/) ·
[Settings & Outputs](https://cmu-delphi.github.io/AutoDelphiRF/reference/) ·
[Web Application](https://cmu-delphi.github.io/AutoDelphiRF/web-app/))

AutoDelphiRF is an integrated framework for modeling, forecasting, and evaluating revisions in
real-time surveillance data.

Revision archives are rarely simple: reporting schedules vary, values can be revised downward as
well as upward, and many indicators are fractions rather than counts. AutoDelphiRF turns these
varied reporting histories into a consistent forecasting workflow.

**Built for real surveillance data**

- **Automatic.** Diagnoses the archive and derives the modeling settings from it; you choose the
  target lag, guided by the diagnosis.
- **Count data.** Supports negative updates: counts that are revised downward in later reports.
- **Fraction data.** Forecasts shares as well as counts, such as ILINet or the fraction of doctor
  visits, insurance claims, or emergency-department visits for a given condition.
- **Irregular revisions.** Learns from every intermediate report, such as weekly data updated on
  several days each week.

See the [static interface demonstration](https://cmu-delphi.github.io/AutoDelphiRF/demo.html)
without installing the package. The demonstration is illustrative and does not
upload data or run models.

> [!IMPORTANT]
> **Development status**
>
> AutoDelphiRF is under active development, and the associated manuscript is
> currently in preparation. The **`dev` branch is currently the recommended
> branch for use and testing**. Interfaces, functionality, and documentation
> may change prior to the first stable release.
>
> Feedback and bug reports are welcome. Please open a GitHub issue if you
> encounter any problems.

## Installation

AutoDelphiRF needs Python 3.10 or newer, R with `Rscript`, and the R packages
[DelphiRF](https://github.com/cmu-delphi/DelphiRF/tree/refactor-clean) (branch `refactor-clean`),
`jsonlite`, `data.table`, and `arrow` (for the default Parquet format).

```bash
Rscript -e 'install.packages(c("remotes", "jsonlite", "data.table", "arrow"), repos="https://cloud.r-project.org"); remotes::install_github("cmu-delphi/DelphiRF@refactor-clean", dependencies=TRUE)'

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "autodelphirf[parquet] @ git+https://github.com/cmu-delphi/AutoDelphiRF.git@dev"
```

Replace `python3.10` with the name of your Python 3.10+ interpreter. If R `arrow` cannot be
installed, omit it and use `--triangle-format csv`. For an editable copy, clone the `dev` branch
and run `python -m pip install -e ".[parquet]"`. See
[Installation](https://cmu-delphi.github.io/AutoDelphiRF/get-started/installation.html) for
details and troubleshooting.

## Input data

One CSV or gzipped CSV file in which each row is one version of a value, as it was known on a
report date:

| geo_value | reference_date | report_date | value |
|---|---|---|---:|
| ak | 2024-03-04 | 2024-03-06 | 118 |
| ak | 2024-03-04 | 2024-03-13 | 142 |
| ak | 2024-03-04 | 2024-03-20 | 147 |
| ak | 2024-03-05 | 2024-03-06 | 95 |

- **Reference date:** when the measured event or surveillance period occurred.
- **Report date:** when that value was reported or updated.
- **Reporting lag:** the days from the reference date to the report date.
- **Target lag:** the lag at which a value is treated as the target to forecast.

Column names can differ; map them in the web application or with the command-line options.
Counts, precomputed rates or percentages, and fractions supplied as numerator and denominator
columns are supported. A file without a location column can be treated as a single location
with `--no-geo`.

## Set up a new indicator

### Local web application (recommended)

```bash
autodelphirf web
```

It opens <http://127.0.0.1:8765>; the page and your data stay on your computer. It leads you
through describing the archive, reviewing the diagnosis, choosing a target lag, recreating
historical forecasts, and reviewing the results. Use `--port` and `--out` to change the port or
working directory, and `--no-browser` to start it without opening a browser. See
[Web Application](https://cmu-delphi.github.io/AutoDelphiRF/web-app/).

### Command line

Inspect the archive, then run the complete retrospective analysis with your chosen target lag:

```bash
autodelphirf diagnose --archive path/to/your_archive.csv
autodelphirf run --archive path/to/your_archive.csv --name mydata --target-lag 28
```

Diagnosis writes no files and fits no model. It shows a suggested range for the target lag
rather than choosing it: from the earliest lag at which 90% of historical records are within 10%
relative error to the earliest at which 90% are within 1%. A shorter target lag uses more recent
information but may define targets that are still changing; a longer one uses more stable
targets but excludes more recent information.

`run` checks the archive, prepares the data, recreates the historical forecasts using only the
reports available on each date, and writes predictions and assessment tables under
`autodelphirf_work`. Settings other than the target lag (reporting cadence, revision feature
lags, training window, retraining calendar) are derived from the diagnosis unless you supply
them. For other column names:

```bash
autodelphirf run --archive path/to/your_archive.csv --name mydata \
  --geo-col location_id --reference-col event_date --report-col issue_date \
  --value-col count --value-type count --target-lag 28
```

To record the whole analysis in one JSON file, create a starter file with
`autodelphirf init --kind raw --name mydata --output mydata-raw.json`, edit it, and pass it to
`diagnose` and `run` with `--raw-config`. A runnable example is included:

```bash
autodelphirf diagnose --raw-config examples/my_archive.json
autodelphirf run --raw-config examples/my_archive.json
```

See [Your first revision forecast](https://cmu-delphi.github.io/AutoDelphiRF/get-started/first-forecast.html),
[Commands and options](https://cmu-delphi.github.io/AutoDelphiRF/reference/cli.html), and
[Configuration](https://cmu-delphi.github.io/AutoDelphiRF/reference/configuration.html).

## Continue for an existing indicator

When a newer complete export of the same archive arrives (earlier records included, not only
the latest rows), replace the archive file named in the original configuration and run:

```bash
autodelphirf update --raw-config examples/my_archive.json
```

The update checks that the preparation settings match the first run, keeps every forecast already
issued, scores old forecasts whose targets are now reported, forecasts the new records, and
appends them to the forecast ledger. It fits new models only when a retraining origin is due.
Run it for every new report date: forecasts cannot later be issued as of a report date that was
skipped. On a scheduled
retraining date with no new reports, add `--as-of-date YYYY-MM-DD`. Keep the whole working
directory, which later updates need.

## Results

```text
autodelphirf_work/
├── mydata.json
├── mydata/                         prepared data and preparation.json
└── results/
    ├── predictions.csv.gz          row-level forecasts of the latest run or update
    ├── forecast_ledger.csv.gz      every issued forecast, scored once its target is reported
    ├── reassessment_decisions.csv.gz
    ├── reassessment_by_age.csv     forecast-to-forecast reassessment
    ├── web_tables/                 score summaries for the web application
    ├── models/
    ├── resolved_config.json        the settings actually used
    └── run_manifest.json           run and input provenance
```

Assessment, including reassessment, calibration, and PIT diagnostics, can be recomputed from
saved results without refitting:

```bash
autodelphirf assess --results autodelphirf_work/results
```

See [Understanding the outputs](https://cmu-delphi.github.io/AutoDelphiRF/get-started/outputs.html),
[Output files](https://cmu-delphi.github.io/AutoDelphiRF/reference/outputs.html), and
[Post-forecast assessment](https://cmu-delphi.github.io/AutoDelphiRF/tutorials/reassessment.html).

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The slower integration tests also require R and a compatible DelphiRF installation. See the
[Developer guide](https://cmu-delphi.github.io/AutoDelphiRF/developers/).

## License

AutoDelphiRF is distributed under the MIT License. See `LICENSE`.
