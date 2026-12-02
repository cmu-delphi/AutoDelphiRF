"""Generate the synthetic revision archive behind the interactive homepage figure.

The archive describes one synthetic location reporting a percentage (for
example, the share of outpatient visits with a given diagnosis) daily from
1 March 2021 to 30 June 2022, with two epidemic waves. It is synthetic: no value
or date corresponds to a real surveillance system. Only its *revision pattern*
is taken from real data.

* Values at the target lag (60 days) follow a low baseline with a modest spring
  rise and two epidemic waves (August 2021 and January 2022), smooth day-to-day
  noise, and a mild reference-weekday effect.
* Earlier releases follow a revision pattern estimated from the checked-in
  example archive (``examples/my_archive.csv``), using every real reference
  date with a complete set of releases at lags 0-60 and the ratio of the value
  reported at each lag to the value at lag 60:

  - a completeness curve: the median ratio at each lag, made non-decreasing
    (about 72% of the target value in the first days, 96% after a week);
  - a reference-weekday effect on early releases: the median deviation of each
    weekday's early ratios (Sunday reference dates, for example, are first
    reported much less completely);
  - a dependence on the epidemic trend: for each lag, the slope of the log
    ratio on the 7-day log growth of the target values (within each real
    location). Early releases are less complete while values rise and more
    complete while they fall, so provisional values lag behind turning points;
  - a slow drift of the whole pattern over time: on each calendar date, the
    31-day rolling median of the real residuals (after the effects above) at
    each lag, averaged over the real locations. Real reporting completeness
    changes over months (it was low during both real waves and high in the
    autumn between them), so a model trained on recent history can be wrong
    when reporting changes;
  - random variation whose spread at each lag is a fixed fraction
    (``NOISE_SCALE``) of the real data's robust spread, shared across the
    releases of a reference date and correlated between neighbouring dates.

  The pattern is therefore systematic, as in the real data, but less noisy.

The output has columns ``geo_value``, ``reference_date``, ``report_date``, and
``value`` (percent). Usage, from the repository root:

    python website/scripts/make_synthetic_archive.py autodelphirf_work/explorer/synthetic_archive.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_LAG = 60
FIRST_REFERENCE = pd.Timestamp("2021-03-01")
LAST_REPORT = pd.Timestamp("2022-06-30")
SEED = 20210601
# Fraction of the real data's spread of revision ratios kept in the synthetic data.
NOISE_SCALE = 0.5


def real_revision_ratios(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Ratios (value at lag l) / (value at lag 60), l = 0..60, one row per real
    reference date, and the values at lag 60."""
    archive = pd.read_csv(path)
    archive["fraction"] = archive.value_covid / archive.value_total
    wide = archive.pivot_table(index=["geo_value", "time_value"], columns="lag",
                               values="fraction")
    wide = wide.reindex(columns=range(TARGET_LAG + 1)).dropna()
    ratios = wide.div(wide[TARGET_LAG], axis=0)
    # Guard against degenerate trajectories (a zero or extreme first report).
    keep = (np.isfinite(ratios).all(axis=1) & (ratios > 0.05).all(axis=1)
            & (ratios < 6).all(axis=1))
    return ratios[keep], wide.loc[keep, TARGET_LAG]


def revision_pattern(ratios: pd.DataFrame, target: pd.Series
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Completeness curve, robust log spread by lag, weekday effect on early
    releases, slope of the log ratio on 7-day log growth by lag, and the drift
    of the pattern over calendar time (dates x lags)."""
    log_ratios = np.log(ratios)
    completeness = np.exp(log_ratios.median()).to_numpy()
    completeness = np.minimum.accumulate(completeness[::-1])[::-1]  # non-decreasing in lag
    spread = ((log_ratios.quantile(0.75) - log_ratios.quantile(0.25)) / 1.349).to_numpy()
    early = log_ratios.iloc[:, :4]
    weekday = pd.to_datetime(early.index.get_level_values("time_value")).dayofweek
    effect = early.sub(early.median(), axis=1).groupby(weekday).median().mean(axis=1)
    growth = np.log(target).groupby(level="geo_value").diff(7).clip(-1, 1)
    known = growth.notna()
    x = growth[known]
    y = log_ratios[known]
    y = y - y.groupby(level="geo_value").transform("median")
    slope = (y.sub(y.mean()).mul(x - x.mean(), axis=0).sum() / ((x - x.mean()) ** 2).sum()).to_numpy()
    slope[-1] = 0.0
    effect = effect.reindex(range(7), fill_value=0.0).to_numpy()

    residual = (log_ratios - np.log(completeness)
                - np.outer(effect[weekday], (1 - completeness) / (1 - completeness[0]))
                - np.outer(growth.fillna(0.0), slope))
    by_location = []
    for _, frame in residual.groupby(level="geo_value"):
        frame = frame.set_axis(pd.to_datetime(frame.index.get_level_values("time_value")))
        frame = frame.asfreq("D")
        by_location.append(frame.rolling(31, center=True, min_periods=10).median())
    drift = pd.concat(by_location).groupby(level=0).mean().sort_index()
    drift[TARGET_LAG] = 0.0
    return completeness, spread, effect, slope, drift


def mature_values(dates: pd.DatetimeIndex, rng: np.random.Generator
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic values (percent) at the target lag, and the noise-free level."""
    t = (dates - FIRST_REFERENCE).days.to_numpy(float)

    def wave(peak_date: str, height: float, rise: float, fall: float) -> np.ndarray:
        centre = (pd.Timestamp(peak_date) - FIRST_REFERENCE).days
        spread = np.where(t < centre, rise, fall)
        return height * np.exp(-0.5 * ((t - centre) / spread) ** 2)

    # A modest spring rise (before the figure's 1 June start) gives the first
    # models a training history with some variation in level; without it the
    # lasso shrinks the level coefficient and early forecasts stay anchored at
    # the baseline when the first wave arrives.
    level = (0.6 + wave("2021-04-15", 0.9, 14, 18) + wave("2021-08-22", 3.2, 17, 22)
             + wave("2022-01-10", 5.4, 13, 18))
    # Smooth multiplicative noise (AR(1) on the log scale) and a weekday effect.
    noise = np.zeros(len(t))
    for i in range(1, len(t)):
        noise[i] = 0.85 * noise[i - 1] + rng.normal(0, 0.025)
    weekday = np.where(dates.dayofweek >= 5, -0.06, 0.02)
    return np.round(level * np.exp(noise + weekday), 4), level


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="CSV file to write")
    parser.add_argument("--source", type=Path,
                        default=Path(__file__).resolve().parents[2] / "examples" / "my_archive.csv",
                        help="real archive providing revision trajectories")
    arguments = parser.parse_args()

    rng = np.random.default_rng(SEED)
    ratios, real_target = real_revision_ratios(arguments.source)
    completeness, spread, weekday_effect, growth_slope, drift = revision_pattern(ratios, real_target)
    references = pd.date_range(FIRST_REFERENCE, LAST_REPORT, freq="D")
    target, level = mature_values(references, rng)
    log_level = np.log(level)
    growth = np.concatenate([np.zeros(7), log_level[7:] - log_level[:-7]])

    # Log-scale revision factor for each (reference date, lag): the completeness
    # curve, a weekday effect that fades as releases complete, the trend effect,
    # the drift of the real pattern on the same calendar dates (zero outside them),
    # and noise made of
    # a component shared across lags (correlated between neighbouring dates)
    # and a smaller lag-to-lag component.
    lags = np.arange(TARGET_LAG + 1)
    incompleteness = (1 - completeness) / (1 - completeness[0])
    shared = np.zeros(len(references))
    for i in range(len(references)):
        previous = shared[i - 1] if i else 0.0
        shared[i] = 0.6 * previous + np.sqrt(1 - 0.6 ** 2) * rng.normal()
    sigma = NOISE_SCALE * spread
    sigma[TARGET_LAG] = 0.0
    log_factor = (np.log(completeness)[None, :]
                  + weekday_effect[references.dayofweek.to_numpy()][:, None] * incompleteness[None, :]
                  + growth[:, None] * growth_slope[None, :]
                  + drift.reindex(references).fillna(0.0).to_numpy()
                  + sigma[None, :] * (0.8 * shared[:, None]
                                      + 0.6 * rng.normal(size=(len(references), len(lags)))))

    rows = []
    for i, reference in enumerate(references):
        for lag in lags:
            report = reference + pd.Timedelta(days=int(lag))
            if report > LAST_REPORT:
                break
            rows.append((reference, report, round(float(target[i] * np.exp(log_factor[i, lag])), 4)))
    frame = pd.DataFrame(rows, columns=["reference_date", "report_date", "value"])
    frame.insert(0, "geo_value", "synthetic")
    frame["reference_date"] = frame.reference_date.dt.strftime("%Y-%m-%d")
    frame["report_date"] = frame.report_date.dt.strftime("%Y-%m-%d")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(arguments.output, index=False)
    print(f"Wrote {len(frame):,} rows ({len(references)} reference dates, "
          f"revision pattern from {len(ratios)} real trajectories) to {arguments.output}")


if __name__ == "__main__":
    main()
