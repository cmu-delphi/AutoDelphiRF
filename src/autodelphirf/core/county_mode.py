"""County mode: the memory- and runtime-lean ways of computing the same results, for datasets with many
locations (e.g. every US county).

A dataset's ``county_mode`` is ``"auto"`` (default), ``"on"`` or ``"off"``. ``"auto"`` turns it on for daily
data with more than ``COUNTY_MODE_LOCATIONS`` locations. County mode only uses computations that give
identical results:

* the ``compact_exact`` pooling backend (``revroute.pooling.compact``), with stage 1 linked without storing
  the admissible pairs and stage 2 scoring only candidates that can change the choice (bound pruning);
* stage-2 pool states in memory-mapped files in the run's output folder (removed when stage 2 ends);
* the backtest one origin at a time (``backtest_by_origin``);
* each origin's DelphiRF pool fits in batches of about ``FIT_BATCH_ROWS`` triangle rows, ``FIT_BATCH_WORKERS``
  R processes at a time, each loading only its fits' rows (``models.batched_fit``);
* by default (``chunked_backtest``), ``run``'s backtest never loads the whole triangle: each origin from a
  slice of the prepared files, the assessment location chunk by location chunk
  (``workflow.county_backtest``).

Settings that change results -- selective stage 2 and the rounding resolution of the pool targets -- are
never switched on by county mode; they stay explicit settings.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

#: More locations than this, with daily data, turn ``county_mode: auto`` on.
COUNTY_MODE_LOCATIONS = 500
COUNTY_MODE_CHOICES = ("auto", "on", "off")
#: Triangle rows one batched DelphiRF fit process loads (about; a single fit may exceed it), and processes at once.
FIT_BATCH_ROWS = 2_000_000
FIT_BATCH_WORKERS = 3

# The county-mode settings in effect in this process (set by ``active``; inherited by forked workers).
_ACTIVE: dict = {}


def check_county_mode(value) -> str:
    if value not in COUNTY_MODE_CHOICES:
        raise ValueError(f"county_mode must be one of {list(COUNTY_MODE_CHOICES)}, got {value!r}")
    return value


def resolve_county_mode(requested: str, locations: int, temporal_resolution: str) -> bool:
    """Whether county mode is on: ``"on"``/``"off"`` as given; ``"auto"``: daily data with more than
    ``COUNTY_MODE_LOCATIONS`` locations."""
    requested = check_county_mode(requested)
    if requested != "auto":
        return requested == "on"
    return str(temporal_resolution).lower() == "daily" and int(locations) > COUNTY_MODE_LOCATIONS


@contextmanager
def active(state_dir: Path):
    """County mode's settings for the code run inside (the stage-2 state files go in ``state_dir``)."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    previous = dict(_ACTIVE)
    _ACTIVE.update(pool_backend="compact_exact", stage1_linkage="best_candidate", stage2_prune=True,
                   stage2_state_dir=str(state_dir), fit_batch_rows=FIT_BATCH_ROWS,
                   fit_batch_workers=FIT_BATCH_WORKERS)
    try:
        yield
    finally:
        _ACTIVE.clear()
        _ACTIVE.update(previous)


def setting(name: str, default=None):
    """A county-mode setting, or ``default`` when county mode is not active."""
    return _ACTIVE.get(name, default)
