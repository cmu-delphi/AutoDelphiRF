"""Switches of the ``compact_exact`` pooling backend. County mode (``core.county_mode``) turns the ones
that give identical results on for large daily datasets; otherwise each is an environment variable, off by
default. The backend itself: ``AUTODELPHIRF_POOL_BACKEND=compact_exact`` (``revroute.pooling.plan``).
Within it:

=====================================  =========================================================  ===============
Variable                               Effect                                                     Results
=====================================  =========================================================  ===============
``AUTODELPHIRF_STAGE1_LINKAGE``        ``best_candidate``: stage 1 without storing the            same
                                       admissible pairs (``stage1_best_candidate``)
``AUTODELPHIRF_STAGE2_PRUNE``          ``1``: skip exact scores that cannot change the greedy's   same
                                       choice (bounds with a 1e-9 rounding margin that is
                                       checked empirically, not bounded formally);
                                       ``AUTODELPHIRF_STAGE2_PRUNE_CHECK=1`` also scores every
                                       pruned pair and asserts
``AUTODELPHIRF_STAGE2_STATE_DIR``      a directory: stage-2 pool states in memory-mapped files    same
                                       there instead of in memory
``AUTODELPHIRF_STAGE2_SEARCH``         ``sweep`` (experimental): instead of the greedy merge,     **different**
                                       a quantile-ordered stack sweep per lag group and an
                                       adjacent-lag sweep per location (``sweep_merge``)
``AUTODELPHIRF_STAGE1``                ``skip`` (experimental): stage 2 starts from single        **different**
                                       tasks instead of the stage-1 pools
``AUTODELPHIRF_STAGE2_TOLERANCE``      z >= 0 (experimental, sweep only; default 0): a pair       **different**
                                       also merges when Delta <= z SE(Delta) or the merge
                                       changes no row's loss (``sweep_merge``); rows of a
                                       location within one block of ``AUTODELPHIRF_STAGE2_
                                       TOLERANCE_BLOCK_DAYS`` reference days (default 28)
                                       form one cluster of SE(Delta)
``AUTODELPHIRF_STAGE2_SELECTIVE``      ``1``: pools with at least I* episodes never start a       **different**
                                       stage-2 merge; I* is ``AUTODELPHIRF_STAGE2_INITIATOR_
                                       EPISODES`` (default ``DEFAULT_INITIATOR_EPISODES``)
=====================================  =========================================================  ===============
"""
from __future__ import annotations

import os

from ....core.county_mode import setting as county_setting

#: Selective stage 2: the default I* (unique location x reference date episodes of a pool).
DEFAULT_INITIATOR_EPISODES = 1440


def stage1_linkage() -> str:
    """``pairs`` (default: the admissible pairs are stored and linked) or ``best_candidate``."""
    value = county_setting("stage1_linkage") or os.environ.get("AUTODELPHIRF_STAGE1_LINKAGE", "pairs")
    if value not in ("pairs", "best_candidate"):
        raise ValueError(f"AUTODELPHIRF_STAGE1_LINKAGE must be 'pairs' or 'best_candidate', got {value!r}")
    return value


def stage2_prune() -> bool:
    return bool(county_setting("stage2_prune")) or os.environ.get("AUTODELPHIRF_STAGE2_PRUNE", "0") == "1"


def stage2_prune_check() -> bool:
    return os.environ.get("AUTODELPHIRF_STAGE2_PRUNE_CHECK", "0") == "1"


def stage2_state_dir():
    """The directory for memory-mapped stage-2 states, or None (in memory)."""
    value = county_setting("stage2_state_dir") or os.environ.get("AUTODELPHIRF_STAGE2_STATE_DIR")
    if not value:
        return None
    if not os.path.isdir(value):
        raise ValueError(f"AUTODELPHIRF_STAGE2_STATE_DIR is not a directory: {value!r}")
    return value


def stage2_initiator_episodes():
    """I* for selective stage 2, or None (every pool may start a merge)."""
    if os.environ.get("AUTODELPHIRF_STAGE2_SELECTIVE", "0") != "1":
        return None
    value = float(os.environ.get("AUTODELPHIRF_STAGE2_INITIATOR_EPISODES", DEFAULT_INITIATOR_EPISODES))
    if not value > 0:
        raise ValueError(f"AUTODELPHIRF_STAGE2_INITIATOR_EPISODES must be positive, got {value!r}")
    return value


def stage2_search() -> str:
    """``greedy`` (default: the reference greedy merge) or ``sweep`` (experimental; different pools)."""
    value = os.environ.get("AUTODELPHIRF_STAGE2_SEARCH", "greedy")
    if value not in ("greedy", "sweep"):
        raise ValueError(f"AUTODELPHIRF_STAGE2_SEARCH must be 'greedy' or 'sweep', got {value!r}")
    return value


def stage1_skipped() -> bool:
    """``AUTODELPHIRF_STAGE1=skip`` (experimental): stage 2 starts from single tasks (different pools)."""
    value = os.environ.get("AUTODELPHIRF_STAGE1", "on")
    if value not in ("on", "skip"):
        raise ValueError(f"AUTODELPHIRF_STAGE1 must be 'on' or 'skip', got {value!r}")
    return value == "skip"


def stage2_tolerance() -> float:
    """``AUTODELPHIRF_STAGE2_TOLERANCE=z`` (experimental, sweep search only; different pools): besides
    ``Delta < 0``, a pair merges when ``Delta <= z * SE(Delta)`` or the merge changes no row's loss
    (``bv_pinball.sweep_merge``). 0 (default) keeps the risk rule."""
    raw = os.environ.get("AUTODELPHIRF_STAGE2_TOLERANCE", "0")
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not value >= 0:
        raise ValueError(f"AUTODELPHIRF_STAGE2_TOLERANCE must be a number >= 0, got {raw!r}")
    return value


def stage2_tolerance_block_days() -> int:
    """``AUTODELPHIRF_STAGE2_TOLERANCE_BLOCK_DAYS`` (default 28): rows of one location whose reference dates
    fall in the same block of this many days form one cluster of the tolerance's standard error."""
    raw = os.environ.get("AUTODELPHIRF_STAGE2_TOLERANCE_BLOCK_DAYS", "28")
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"AUTODELPHIRF_STAGE2_TOLERANCE_BLOCK_DAYS must be a positive integer, got {raw!r}")
    return int(raw)
