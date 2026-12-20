"""Stage 3 of the ``compact_exact`` pooling backend: its stage 1 at one origin.

The same pools as the reference backend (``revroute.pooling.plan``) from less memory: the prepared
triangle may be read a group of locations at a time (``chunks.PreparedChunks``), ``N_0`` is implicit
(``clustering.LagNeighbours``), and opt-in selective stage 2 takes each task's episodes. Everything
else -- preserved pools, credibility pooling, files, checkpoints, progress -- is
``shared.plan.learn_pools``.
"""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import pandas as pd

from .bv_pinball import (QUANTILE_LEVELS, quantile_adaptive_partitions, cdf_credibility,  # noqa: F401
                         revision_targets, stage2_initiator_episodes, task_episode_keys, task_row_clusters)
from .clustering import LagNeighbours, sparse_task_pooling
from .settings import stage1_skipped, stage2_tolerance, stage2_tolerance_block_days
from .geometry import EpisodeSummaryCache, assemble_task_geometry, task_summaries
from ..shared.plan import QUANTILE_POOLS_FILE, OriginPools, PoolingBackend, learn_pools  # noqa: F401
from ....core.history import rolling_completed_training
from ....core.defaults import DEFAULT_REVROUTE_POOL_RESOLUTION, provisional_column


_SUMMARY_JOB = None  # (prepared, cutoff, training days, target lag, releases, options), shared with forked workers


def _chunk_summary(k):
    prepared, cutoff, training_days, target_lag, releases, options = _SUMMARY_JOB
    return task_summaries(rolling_completed_training(prepared.chunk(k), cutoff, training_days, releases),
                          target_lag, episode_cache=EpisodeSummaryCache(), **options)


def chunk_summaries(prepared, cutoff, training_days: int, target_lag: int, releases, options, workers: int = 1):
    """The task summaries of every location chunk of ``prepared``, in chunk order. Each chunk is read and
    summarized on its own (the summaries are computed within each location), so ``workers`` > 1 reads and
    summarizes that many chunks at a time in forked processes, with the same summaries; memory then holds
    up to ``workers`` chunks at once."""
    global _SUMMARY_JOB
    count = len(prepared)
    _SUMMARY_JOB = (prepared, cutoff, int(training_days), int(target_lag), releases, options)
    try:
        if workers > 1 and count > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(min(int(workers), count)) as pool:
                return pool.map(_chunk_summary, range(count), chunksize=1)
        return [_chunk_summary(k) for k in range(count)]
    finally:
        _SUMMARY_JOB = None


def _compact_stage1(prepared, item, cutoff: pd.Timestamp, pool_workers: int, episode_cache) -> OriginPools | None:
    """The compact stage 1 at one origin; ``prepared`` is a frame or a ``chunks.PreparedChunks``."""
    # ``prepared`` may be a compact.chunks.PreparedChunks: the triangle read location chunk by location chunk.
    chunked = hasattr(prepared, "chunks") and not isinstance(prepared, pd.DataFrame)
    # Stage 1 skipped: no stage-1 features (episode summaries, profiles, curves, stages) and no linkage.
    summary_options = dict(target_column=str(item.target_column),
                           value_column=provisional_column(item.target_column),
                           train_genuine_events_only=True, features=not stage1_skipped())
    if chunked:
        # Location chunks, each reduced to its task summaries before the next is read: the
        # summaries are computed within a location, so they are those of the whole triangle.
        training = None
        # A chunk may hold only part of each location's history (the chunked backtest's slice);
        # its scales are then measured from the releases it was given (core.log_scale).
        releases = prepared.releases_at(cutoff)
        prototypes = assemble_task_geometry(chunk_summaries(
            prepared, cutoff, int(item.training_days), int(item.target_lag), releases, summary_options,
            workers=pool_workers))
        built = sparse_task_pooling(None, int(item.target_lag), workers=pool_workers, prototypes=prototypes,
                                    link=not stage1_skipped()) if prototypes is not None else None
    else:
        training = rolling_completed_training(prepared, cutoff, int(item.training_days))
        # Trajectories and the stage term use the transformed releases Z_itl on
        # the same smoothing level as the target Z*_it (Eqs. 3.5-3.6).
        built = sparse_task_pooling(training, int(item.target_lag), workers=pool_workers,
                                    episode_cache=episode_cache, link=not stage1_skipped(), **summary_options)
    if built is None:
        return None
    # AUTODELPHIRF_STAGE1=skip (experimental): no linkage was run; stage 2 starts from single tasks, and the
    # geometry still gives N_0 and the revision targets.
    geometry, labels, threshold, _, prototypes = built
    if chunked:  # the case revisions came with the chunks' summaries
        ys = [prototypes.case_revisions[rows] for rows in prototypes.rows]
    else:
        ys = revision_targets(training, int(item.target_lag), prototypes,
                              target_column=str(item.target_column),
                              value_column=provisional_column(item.target_column))
    # N_0 of every task, implicitly (LagNeighbours): nbrs[i] is structural_candidates(geometry, i).
    nbrs = LagNeighbours.from_geometry(geometry)
    # Opt-in selective Stage 2: each task's episodes, for the support of the pools.
    min_support = stage2_initiator_episodes()
    initiator = None
    if min_support is not None:
        if prototypes.case_days is None:
            raise ValueError("selective Stage 2 needs the case reference dates of the task summaries")
        initiator = (task_episode_keys(geometry.tasks, prototypes.rows, prototypes.case_days), min_support)
    summary = {"stage2_initiator_episodes": float(min_support)} if min_support is not None else {}
    options = {"initiator": initiator}
    tolerance = stage2_tolerance()
    if tolerance > 0:  # experimental: merges within z standard errors of Delta (sweep search only)
        if prototypes.case_days is None:
            raise ValueError("AUTODELPHIRF_STAGE2_TOLERANCE needs the case reference dates of the task summaries")
        block = stage2_tolerance_block_days()
        options["row_clusters"] = task_row_clusters(geometry.tasks, prototypes.rows, prototypes.case_days, block)
        summary.update(stage2_tolerance=float(tolerance), stage2_tolerance_block_days=float(block))
    return OriginPools(
        tasks=geometry.tasks, labels=labels, threshold=threshold, ys=ys, nbrs=nbrs, lag_groups=geometry.lags,
        partition_options=options, summary=summary)


def learn_task_pools(prepared: pd.DataFrame, schedule: pd.DataFrame, output: Path,
                     *, preserve_existing: bool = False, pool_workers: int = 1,
                     pool_resolution: float = DEFAULT_REVROUTE_POOL_RESOLUTION,
                     progress_total: int | None = None, episode_cache=None,
                     current_output: Path | None = None) -> Path:
    """Learn RevRoute pools independently at every scheduled origin.

    ``prepared`` is the prepared triangle as one frame, or a ``compact.chunks.PreparedChunks`` that reads it a
    group of locations at a time; the task summaries are computed within each location, so both give the
    same pools, the second without holding every location's rows at once.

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
    backend = PoolingBackend(stage1=_compact_stage1, credibility=cdf_credibility,
                             partitions=quantile_adaptive_partitions)
    return learn_pools(prepared, schedule, output, backend, preserve_existing=preserve_existing,
                       pool_workers=pool_workers, pool_resolution=pool_resolution,
                       progress_total=progress_total, episode_cache=episode_cache,
                       current_output=current_output)


__all__ = ["QUANTILE_LEVELS", "QUANTILE_POOLS_FILE", "learn_task_pools"]
