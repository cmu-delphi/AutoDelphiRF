"""Stage 3: RevRoute task pooling, with no estimator implementation.

RevRoute ends at a prospective ``(location, lag) -> pool`` assignment for
each retraining origin.  The following model-training stage sends those pools
to the installed DelphiRF package.  Keeping this module estimator-free makes
it impossible to accidentally label a Python quantile regression as DelphiRF.

This module is the public entry (``learn_task_pools``) and the reference backend's stage 1. The
orchestration shared with the compact backend -- preserved pools, credibility pooling, files,
checkpoints, progress -- is ``shared.plan.learn_pools``.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .bv_pinball import QUANTILE_LEVELS, quantile_adaptive_partitions, cdf_credibility, revision_targets
from .clustering import sparse_task_pooling, structural_candidates
from .shared.plan import QUANTILE_POOLS_FILE, OriginPools, PoolingBackend, learn_pools, pool_backend
from ...core.history import rolling_completed_training
from ...core.defaults import DEFAULT_REVROUTE_POOL_RESOLUTION, provisional_column


def _reference_stage1(prepared: pd.DataFrame, item, cutoff: pd.Timestamp, pool_workers: int,
                      episode_cache) -> OriginPools | None:
    """The reference stage 1 at one origin: the explicit task geometry, its pools and ``N_0`` lists."""
    training = rolling_completed_training(prepared, cutoff, int(item.training_days))
    # Trajectories and the stage term use the transformed releases Z_itl on
    # the same smoothing level as the target Z*_it (Eqs. 3.5-3.6).
    built = sparse_task_pooling(
        training, int(item.target_lag), target_column=str(item.target_column),
        value_column=provisional_column(item.target_column),
        train_genuine_events_only=True, workers=pool_workers, episode_cache=episode_cache)
    if built is None:
        return None
    geometry, labels, threshold, _, prototypes = built
    ys = revision_targets(training, int(item.target_lag), prototypes,
                          target_column=str(item.target_column),
                          value_column=provisional_column(item.target_column))
    nbrs = [np.asarray(structural_candidates(geometry, i), int)
            for i in range(len(geometry.tasks))]
    return OriginPools(tasks=geometry.tasks, labels=labels, threshold=threshold, ys=ys, nbrs=nbrs,
                       lag_groups=geometry.lags)


def learn_task_pools(prepared: pd.DataFrame, schedule: pd.DataFrame, output: Path,
                     *, preserve_existing: bool = False, pool_workers: int = 1,
                     pool_resolution: float = DEFAULT_REVROUTE_POOL_RESOLUTION,
                     progress_total: int | None = None, episode_cache=None,
                     current_output: Path | None = None) -> Path:
    """Learn RevRoute pools independently at every scheduled origin.

    Operational updates must retain the routing decision issued at an earlier
    origin.  New raw releases can add test tasks to that origin, but they must
    not silently relabel its pools and thereby attach an old model filename to
    a different collection of tasks.

    The second stage is BV-Pinball-Q (:mod:`.bv_pinball`): one partition per
    quantile level, written to ``revroute_pools_by_quantile.csv`` (one row per
    task and quantile, column ``tau``), whose path is returned for DelphiRF
    training. ``revroute_pools.csv`` then holds the median (tau = 0.5)
    partition, one row per task, for the pool summaries and assessments. The
    credibility statistics of every origin are kept in the pool summary
    (``kappa_W``, ``kappa_H_raw``) so that a later single-origin update pools
    them over the same training window. ``pool_workers`` runs the quantiles in
    that many processes; the pools do not depend on it.

    ``pool_resolution`` > 0 rounds the revision targets that choose the quantile_adaptive pools
    (and kappa) to a step of that fraction of their 10th-90th percentile spread
    (:func:`.bv_pinball.round_targets`); 0 keeps them exact. It changes results, so an update
    must use the value recorded in the pool summary.
    """
    if pool_backend() == "compact_exact":
        # Explicit opt-in to an engineering backend that reproduces these pools from less memory.
        from .compact import plan as compact_plan
        return compact_plan.learn_task_pools(
            prepared, schedule, output, preserve_existing=preserve_existing,
            pool_workers=pool_workers, pool_resolution=pool_resolution,
            progress_total=progress_total, episode_cache=episode_cache, current_output=current_output)
    # Looked up at call time, so the stage-1 functions can be replaced (tests).
    backend = PoolingBackend(stage1=_reference_stage1, credibility=cdf_credibility,
                             partitions=quantile_adaptive_partitions)
    return learn_pools(prepared, schedule, output, backend, preserve_existing=preserve_existing,
                       pool_workers=pool_workers, pool_resolution=pool_resolution,
                       progress_total=progress_total, episode_cache=episode_cache,
                       current_output=current_output)


__all__ = ["QUANTILE_LEVELS", "QUANTILE_POOLS_FILE", "learn_task_pools"]
