# AutoDelphiRF

**Automated probabilistic revision forecasting for public health surveillance.**

Developed by the [Delphi Research Group](https://delphi.cmu.edu/) at Carnegie Mellon University.

📖 **Documentation: <https://cmu-delphi.github.io/AutoDelphiRF/>**
([Get started](https://cmu-delphi.github.io/AutoDelphiRF/get-started/) ·
[Tutorials](https://cmu-delphi.github.io/AutoDelphiRF/tutorials/) ·
[Reference](https://cmu-delphi.github.io/AutoDelphiRF/reference/))

AutoDelphiRF uses the revision history of a surveillance indicator to estimate how its recently
reported values will change. Give it a raw revision archive (every value as it was reported on
each date) and it diagnoses the reporting process, prepares revision features, fits
quantile-regression models with the statistical methodology of
[DelphiRF](https://github.com/cmu-delphi/DelphiRF), and issues probabilistic forecasts of each
provisional value at a chosen maturity (the *target lag*). It evaluates those forecasts by
replaying history with only the information available at each date, and it can continue as new
releases arrive without discarding saved models or previously issued forecasts.

```text
revision archive → diagnosis → preparation → RevRoute pooling → DelphiRF models → evaluation
```

Each indicator is forecast from its own reporting and revision history, which keeps revision
adjustment independent of any later analysis that combines indicators. A
[static interface demonstration](https://cmu-delphi.github.io/AutoDelphiRF/demo.html) shows the
local web application without installing anything; it does not upload data or run models.

## Installation

Requirements: Python 3.10 or newer, R with `Rscript`, and the R packages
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
installed, omit it and use `--triangle-format csv`. For an editable development install, clone the
`dev` branch and run `python -m pip install -e ".[parquet]"`. Details and troubleshooting:
[Installation](https://cmu-delphi.github.io/AutoDelphiRF/get-started/installation.html).

## Quick start

The recommended way to set up a new indicator is the local web application, which asks for each
decision (above all the target lag) with its evidence:

```bash
autodelphirf web          # opens http://127.0.0.1:8765; data stay on your computer
```

From the terminal, inspect an archive and then run the complete retrospective analysis:

```bash
autodelphirf diagnose --archive path/to/your_archive.csv
autodelphirf run --archive path/to/your_archive.csv --name mydata --target-lag 28
```

The input has one row per `geo_value`, `reference_date`, `report_date`, and `value` (column names
are configurable; fractions can be given as numerator and denominator). Diagnosis suggests a
target-lag range but never chooses the target lag for you. Results are written to
`autodelphirf_work/`. When a newer complete release of the archive arrives, continue with
`autodelphirf update --raw-config <config.json>`.

The repository includes a runnable example, a three-location outpatient-fraction archive:

```bash
autodelphirf run --raw-config examples/my_archive.json
```

It runs three monthly retraining origins (29 October to 28 December 2021) with a 60-day target
lag. Its assessment scores 14,981 genuine forecast cases, with mean absolute error 0.000333 for
DelphiRF and 0.000437 for the carry-forward baseline; the paired bootstrap estimate of the
difference is −0.000103 (95% interval −0.000128 to −0.000078). These numbers document this fixed
example, not performance on other archives. The
[end-to-end tutorial](https://cmu-delphi.github.io/AutoDelphiRF/tutorials/end-to-end.html)
interprets them, including where the baseline remains competitive and how well the intervals are
calibrated.

## Documentation

| Topic | Link |
|---|---|
| Input data, first forecast, outputs | [Get started](https://cmu-delphi.github.io/AutoDelphiRF/get-started/) |
| Worked examples | [Tutorials](https://cmu-delphi.github.io/AutoDelphiRF/tutorials/) |
| Command line, configuration files, output files, Python API, DelphiRF R functions | [Reference](https://cmu-delphi.github.io/AutoDelphiRF/reference/) |
| Local web application | [Web application](https://cmu-delphi.github.io/AutoDelphiRF/web-app/) |
| Publications and citation | [Research](https://cmu-delphi.github.io/AutoDelphiRF/research/) |

The website source is in [`website/`](website/).

## Development status

AutoDelphiRF is pre-release software (version `0.1.1.dev0`), developed on the `dev` branch. The
command line and configuration files are the supported interfaces; the Python API and the web
application may change. Run the tests with:

```bash
python -m pip install -e ".[dev]"
python -m pytest            # slower end-to-end tests also need R and DelphiRF
```

See the [developer guide](https://cmu-delphi.github.io/AutoDelphiRF/developers/). Report problems on
the [issue tracker](https://github.com/cmu-delphi/AutoDelphiRF/issues).

## Citation

AutoDelphiRF builds on the DelphiRF methodology. Please cite:

> Tang, J., Rumack, A., Wilder, B., and Rosenfeld, R. (2025). Real-time forecasting of data
> revisions in epidemic surveillance streams. *PLOS Computational Biology*, 21(11), e1013709.
> <https://doi.org/10.1371/journal.pcbi.1013709>

and the software (with the version or commit you used); BibTeX entries are on the
[Research](https://cmu-delphi.github.io/AutoDelphiRF/research/#citation) page.

## Acknowledgments

This work was supported by the Centers for Disease Control and Prevention (CDC) of the U.S.
Department of Health and Human Services (HHS) under award numbers U01IP001121 and NU38FT000005 and
contract number 75D30123C15907, and by the McCune Foundation under award number 2020049601.
Any opinions, findings, and conclusions or recommendations expressed in this material are those of
the authors and do not necessarily reflect the views of the United States of America Department of
Health and Human Services, Centers for Disease Control and Prevention.

## License

AutoDelphiRF is distributed under the MIT License. See [`LICENSE`](LICENSE).
