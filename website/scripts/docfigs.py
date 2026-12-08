"""Shared plotting style and figures of the example run for the documentation.

Import from a page with::

    import sys, pathlib
    sys.path.insert(0, str(next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
                                if (p / "_quarto.yml").exists()) / "scripts"))
    import docfigs
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

# Inside a Quarto/Jupyter kernel the inline backend displays figures; elsewhere
# (scripts, tests) fall back to a non-interactive backend.
try:
    get_ipython  # type: ignore[name-defined]  # noqa: B018
except NameError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Palette from cmu-delphi/delphidocs (data-raw/colours.R).
FG = "#172431"
SKIBO_RED = "#941120"
CMU_RED = "#C41230"
BERKELEY_BLUE = "#002676"
HIGHLANDS_BLUE = "#007BC0"
GOLD = "#FDB515"
PURPLE = "#8C338F"
GREEN = "#368f33"
GREY = "#8a94a3"
LIGHT = "#e8ecf2"

METHOD_COLORS = {"delphirf": SKIBO_RED, "baseline_null": GREY}
METHOD_LABELS = {"delphirf": "RevRoute–DelphiRF", "baseline_null": "Carry-forward baseline"}


def website_root() -> Path:
    here = Path.cwd()
    return next(p for p in [here, *here.parents] if (p / "_quarto.yml").exists())


def repository_root() -> Path:
    return website_root().parent


def use_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Open Sans", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.edgecolor": "#5b6573",
        "axes.labelcolor": FG,
        "axes.titlecolor": BERKELEY_BLUE,
        "axes.titlesize": 11.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e3e7ed",
        "grid.linewidth": 0.8,
        "xtick.color": "#3b4452",
        "ytick.color": "#3b4452",
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.prop_cycle": matplotlib.cycler(color=[SKIBO_RED, HIGHLANDS_BLUE, GOLD, PURPLE,
                                                    GREEN, BERKELEY_BLUE]),
    })


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def forecast_fan(path: Path | None = None, ax=None, scale: float = 100.0):
    """A revision forecast issued on one report date, from the tutorial run.

    Reads ``data/tutorial/example_forecast.csv`` written by
    ``scripts/summarize_tutorial_run.py``. Values are fractions; ``scale``
    converts them to percentages.
    """
    use_style()
    path = path or website_root() / "data" / "tutorial" / "example_forecast.csv"
    frame = pd.read_csv(path, parse_dates=["reference_date", "report_date"])
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.2, 3.6))
    else:
        fig = ax.figure
    x = frame.reference_date
    ax.fill_between(x, frame["q0.025"] * scale, frame["q0.975"] * scale, color=SKIBO_RED,
                    alpha=0.13, lw=0, label="95% interval")
    ax.fill_between(x, frame["q0.1"] * scale, frame["q0.9"] * scale, color=SKIBO_RED,
                    alpha=0.22, lw=0, label="80% interval")
    ax.fill_between(x, frame["q0.25"] * scale, frame["q0.75"] * scale, color=SKIBO_RED,
                    alpha=0.35, lw=0, label="50% interval")
    ax.plot(x, frame["q0.5"] * scale, color=SKIBO_RED, lw=1.8, label="Forecast median")
    ax.plot(x, frame.provisional_value * scale, color=HIGHLANDS_BLUE, lw=1.6, ls=(0, (4, 2)),
            label="Provisional value on the report date")
    ax.plot(x, frame.truth * scale, color=FG, lw=1.6, label="Value at the target lag")
    report = frame.report_date.iloc[0]
    ax.axvline(report, color=BERKELEY_BLUE, lw=1)
    ax.text(report, ax.get_ylim()[1], " report date\n " + report.strftime("%Y-%m-%d"),
            va="top", ha="left", fontsize=8.5, color=BERKELEY_BLUE)
    ax.set_ylabel("Fraction (%)")
    ax.set_xlabel("Reference date")
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.autofmt_xdate()
    return fig


def metric_by_lag(path: Path | None = None, metric: str = "mean_ae", ax=None,
                  scale: float = 100.0, ylabel: str = "Mean absolute error (percentage points)"):
    """Mean error by reporting lag for each method, from the tutorial run."""
    use_style()
    path = path or website_root() / "data" / "tutorial" / "metrics_by_lag.csv"
    frame = pd.read_csv(path)
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.2, 3.3))
    else:
        fig = ax.figure
    for method, group in frame.groupby("method"):
        ax.plot(group.lag, group[metric] * scale, color=METHOD_COLORS.get(method, FG), lw=1.8,
                label=METHOD_LABELS.get(method, method))
    ax.set_yscale("log")
    ax.set_xlabel("Reporting lag $l$ (days)")
    ax.set_ylabel(ylabel)
    ax.legend()
    return fig
