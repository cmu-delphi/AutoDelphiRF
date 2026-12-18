"""Shared stage-3 orchestration of RevRoute pooling: the contract between a pooling backend and the files.

``learn_pools`` runs the scheduled origins for one backend: it checks and continues preserved pools,
pools the credibility statistics across origins, rounds the revision targets, writes the per-quantile
pool file, the pool summary (the completion marker) and checkpoints, and prints progress. A backend
(``PoolingBackend``) supplies only what differs between implementations: its stage 1 at one origin
(``OriginPools``), its CDF credibility statistics and its quantile partitions. The reference backend is
``revroute.pooling.plan``, the compact one ``revroute.pooling.compact.plan``; ``pool_backend`` picks one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd

from .bv_pinball import STAGE2_TIMINGS, peak_memory_gb, pooled_kappa, round_targets, suggest_numba
from .geometry import EpisodeSummaryCache
from ....core.defaults import DEFAULT_REVROUTE_POOL_RESOLUTION, REVROUTE_POOL_RULE, check_pool_resolution
from ....core.io import read_csv

#: Per-quantile pool file written next to ``revroute_pools.csv`` by the ``quantile_adaptive`` rule.
QUANTILE_POOLS_FILE = "revroute_pools_by_quantile.csv"

#: Append a later origin's rows to preserved pool files instead of rewriting them (same files).
APPEND_PRESERVED = True
#: Seconds between progress lines, and between checkpoint writes of the pool files, during a backtest.
PROGRESS_SECONDS = 10.0
CHECKPOINT_SECONDS = 60.0

#: Origins whose pooling takes at least this many seconds also print where the time went.
TIMING_SECONDS = 60.0


def _duration(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


def stage_timing(cutoff, stage1_seconds, credibility_seconds, stage2_seconds, quantile_stats,
                 timings=None) -> str:
    """One line on where an origin's pooling time and memory went: stage 1 (task summaries and
    linkage), the credibility statistics, and stage 2 (its state setup and each quantile's greedy
    merge, run in parallel, with merges and pair evaluations). ``timings``: the backend's stage-2
    measurements (``STAGE2_TIMINGS``), if it records them. Reporting only; it never changes pools."""
    parts = [f"stage 1 {_duration(stage1_seconds)}", f"credibility {_duration(credibility_seconds)}",
             f"stage 2 {_duration(stage2_seconds)}"]
    timed = (timings or {}).get("quantiles") or {}
    if timed:
        setup = timings.get("setup_seconds")
        detail = ([f"state setup {_duration(setup)}"] if setup is not None else []) + [
            f"q{tau:g} {_duration(t['seconds'])} ({quantile_stats.get(tau, {}).get('merges', 0):,} merges, "
            f"{quantile_stats.get(tau, {}).get('pair_evaluations', 0):,} pair evaluations)"
            for tau, t in sorted(timed.items())]
        parts[-1] += " [" + "; ".join(detail) + "]"
        workers = max(t.get("peak_memory_gb", 0.0) for t in timed.values())
        memory = f"peak memory {peak_memory_gb():.1f} GB (main), {workers:.1f} GB (largest stage-2 worker)"
    else:
        memory = f"peak memory {peak_memory_gb():.1f} GB"
    return f"RevRoute pooling time at {cutoff.date()}: " + ", ".join(parts) + f"; {memory}"


#: The pooling backends: ``reference`` (``revroute.pooling``) and ``compact_exact``
#: (``revroute.pooling.compact``, the same pools from less memory).
POOL_BACKENDS = ("reference", "compact_exact")


def pool_backend() -> str:
    """The pooling backend: county mode's choice, else AUTODELPHIRF_POOL_BACKEND (default ``reference``)."""
    from ....core.county_mode import setting as county_setting
    backend = county_setting("pool_backend") or os.environ.get("AUTODELPHIRF_POOL_BACKEND", "reference")
    if backend not in POOL_BACKENDS:
        raise ValueError(f"AUTODELPHIRF_POOL_BACKEND must be 'reference' or 'compact_exact', got {backend!r}")
    return backend


@dataclass
class OriginPools:
    """A backend's stage 1 at one origin: what the shared stage 2 needs, nothing larger."""
    tasks: list                    # (geo_value, lag) of each task, sorted by task identifier
    labels: np.ndarray             # the stage-1 pools, the starting partition of every quantile
    threshold: float               # T_NN
    ys: list                       # each task's revision targets (not yet rounded)
    nbrs: object                   # N_0 of every task (arrays, or the compact backend's LagNeighbours)
    lag_groups: object             # each task's lag, the credibility groups
    partition_options: dict = field(default_factory=dict)   # backend-only partition arguments
    summary: dict = field(default_factory=dict)             # backend-only pool-summary fields


@dataclass(frozen=True)
class PoolingBackend:
    """``stage1(prepared, item, cutoff, pool_workers, episode_cache) -> OriginPools | None``,
    ``credibility(ys, nbrs, groups=...) -> (kappa_origin, info)`` and
    ``partitions(labels, ys, nbrs, kappa, workers=..., **partition_options) -> {tau: (labels, info)}``."""
    stage1: Callable
    credibility: Callable
    partitions: Callable


def estimated_tasks(prepared, schedule: pd.DataFrame) -> int:
    """Locations x lags (0..target lag), an upper bound on the tasks pooled at one origin.

    This intentionally uses information already available before Stage 1: unique locations in an
    in-memory frame, or the one-triangle-file-per-location contract of ``PreparedChunks``. Some
    location-lag pairs may not become tasks, so this estimate is suitable for an early performance
    hint but not for progress accounting."""
    if schedule is None or len(schedule) == 0 or "target_lag" not in schedule:
        return 0
    if isinstance(prepared, pd.DataFrame):
        locations = prepared["geo_value"].nunique() if "geo_value" in prepared else 0
    else:
        locations = len(getattr(prepared, "files", ()))
    return int(locations) * (int(schedule["target_lag"].max()) + 1)


def learn_pools(prepared, schedule: pd.DataFrame, output: Path, backend: PoolingBackend,
                *, preserve_existing: bool = False, pool_workers: int = 1,
                pool_resolution: float = DEFAULT_REVROUTE_POOL_RESOLUTION,
                progress_total: int | None = None, episode_cache=None,
                current_output: Path | None = None) -> Path:
    """Learn RevRoute pools independently at every scheduled origin with ``backend`` (see
    ``revroute.pooling.plan.learn_task_pools`` for the contract of the files)."""
    pool_resolution = check_pool_resolution(pool_resolution)
    output = Path(output)
    suggest_numba(estimated_tasks(prepared, schedule), estimated=True)
    quantile_path = output.with_name(QUANTILE_POOLS_FILE)
    current_output = Path(current_output) if current_output is not None else None
    # The task-level pool file: one partition per quantile (its tau = 0.5 rows are the median pools).
    pool_path = quantile_path
    quantile_keys = ["fold", "tau", "geo_value", "lag"]
    returned_output = current_output or pool_path
    summary_path = output.with_name("revroute_pool_summary.csv")
    old_summary = (read_csv(summary_path, parse_dates=["cutoff"], float_precision="round_trip")
                   if preserve_existing and summary_path.exists() else pd.DataFrame())
    # The summary has one row per completed origin and is the completion marker written after both
    # pool files. It is enough to skip preserved origins and verify append order; loading the pool
    # files here would read millions of task rows on every by-origin call.
    retained_cutoffs = set(pd.to_datetime(old_summary.get("cutoff", pd.Series(dtype="datetime64[ns]"))))
    old_max_fold = (int(old_summary["fold"].max())
                    if not old_summary.empty and "fold" in old_summary else None)
    old = pd.DataFrame()
    if preserve_existing and not APPEND_PRESERVED:
        # Only the explicit full-rewrite mode. Normal updates append and never materialize an earlier
        # task-level pool table.
        old = (read_csv(pool_path, parse_dates=["cutoff"], float_precision="round_trip")
               if pool_path.exists() else pd.DataFrame())
        if not old.empty:
            retained_cutoffs.update(pd.to_datetime(old["cutoff"]))
            old_max_fold = int(old["fold"].max())
    if not old_summary.empty:
        # Pools learned by the removed min_rows rule cannot be continued with the quantile rule.
        recorded_rules = set(old_summary.get("pool_rule", pd.Series(dtype=object)).dropna().astype(str))
        if recorded_rules - {REVROUTE_POOL_RULE}:
            raise ValueError(f"the preserved pools were learned with revroute_pool_rule "
                             f"{sorted(recorded_rules - {REVROUTE_POOL_RULE})}, which has been removed")
        # W and H are pooled across origins, so every origin must use the same targets.
        recorded = set(old_summary.get("pool_resolution", pd.Series(0.0, index=old_summary.index))
                       .fillna(0.0).astype(float))
        if recorded and recorded != {pool_resolution}:
            raise ValueError(f"pool_resolution {pool_resolution:g} differs from the "
                             f"{sorted(recorded)} recorded by earlier origins")
    summaries, quantile_rows = [], []
    # Episode summaries carried from origin to origin; reused only for byte-identical episode inputs.
    # A caller running one origin per call (backtest_by_origin) passes the same cache every time.
    episode_cache = episode_cache if episode_cache is not None else EpisodeSummaryCache(rolling=True)
    # (cutoff, W, H_raw) of every origin with credibility statistics, for the pooled kappa.
    kappa_history = []
    if not old_summary.empty and {"kappa_W", "kappa_H_raw"}.issubset(old_summary):
        # NaN marks a component the origin could not estimate; keep it as such (pooled_kappa
        # skips it), so an update pools exactly what a full run pools.
        kappa_history = [(pd.Timestamp(c), float(w), float(h)) for c, w, h in
                         zip(old_summary.cutoff, old_summary.kappa_W, old_summary.kappa_H_raw)]
    # Rows already in each checkpoint file. Origins come in fold order, so a later checkpoint appends only
    # the new origins' rows (sorted the same way) instead of rewriting every origin, which grew
    # quadratically over a long backtest. A fresh backtest can also discard each flushed chunk: otherwise
    # its per-quantile list retains nine Python dictionaries per task and origin until the final write.
    checkpointed = {}
    stream_fresh = not preserve_existing
    stream_started = {pool_path: False}
    current_started = False

    def stream_current(frame, keys):
        """Write only the origins learned in this call for a one-origin R fitting process."""
        nonlocal current_started
        if current_output is None or frame.empty:
            return
        current_output.parent.mkdir(parents=True, exist_ok=True)
        frame.sort_values(keys).to_csv(current_output, mode="a" if current_started else "w",
                                       header=not current_started, index=False)
        current_started = True

    def stream_frame(path, frame, keys):
        """Append one sorted fresh-run frame without retaining earlier origins."""
        if frame.empty:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        append = stream_started[path]
        frame.sort_values(keys).to_csv(path, mode="a" if append else "w", header=not append, index=False)
        stream_started[path] = True

    def stream_chunk(path, records, keys):
        """Append one sorted fresh-run chunk, then release its Python row dictionaries."""
        if not records:
            return
        stream_frame(path, pd.DataFrame(records), keys)
        records.clear()

    def append_checkpoint(path, records, keys):
        start = checkpointed.get(path)
        if start is None or not path.exists():
            return False
        if len(records) > start:
            pd.DataFrame(records[start:]).sort_values(keys).to_csv(path, mode="a", header=False, index=False)
        checkpointed[path] = len(records)
        return True

    def appendable(path, records):
        """New origins all after the preserved ones, whose file is on disk: appending the new rows (sorted)
        gives the file a full rewrite of old + new would (the sort keys start with fold)."""
        if not preserve_existing or old_max_fold is None or not records or not path.exists():
            return False
        return min(int(r["fold"]) for r in records) > old_max_fold

    def write(final: bool):
        """Write the pools learned so far: checkpoints during the loop, then the final files. One task-level
        pool file is written, the per-quantile file (``pool_path``); the summary is written after it,
        as the completion marker."""
        records, keys = quantile_rows, quantile_keys
        empty_message = "BV-Pinball-Q could not learn any per-quantile task pools"

        def write_summary(with_old: bool):
            summary_frame = pd.DataFrame(summaries)
            if with_old and not old_summary.empty:
                summary_frame = pd.concat([old_summary, summary_frame], ignore_index=True)
            if not summary_frame.empty:
                summary_frame.sort_values("fold").to_csv(summary_path, index=False)

        if stream_fresh:
            pool_path.parent.mkdir(parents=True, exist_ok=True)
            stream_chunk(pool_path, records, keys)
            if final and not stream_started[pool_path]:
                raise ValueError(empty_message)
            write_summary(with_old=False)
            return returned_output
        if final and current_output is not None and not current_started and records:
            stream_current(pd.DataFrame(records), keys)
        if final and preserve_existing and not records and pool_path.exists():
            return returned_output
        if final and APPEND_PRESERVED and appendable(pool_path, records):
            # One origin per call (backtest_by_origin, updates): append instead of rewriting every origin.
            pd.DataFrame(records).sort_values(keys).to_csv(pool_path, mode="a", header=False, index=False)
            write_summary(with_old=True)
            return returned_output
        if not final and append_checkpoint(pool_path, records, keys):
            write_summary(with_old=True)    # one row per origin: rewritten
            return returned_output
        frame = pd.DataFrame(records)
        old_frame = old
        if preserve_existing and old_frame.empty and pool_path.exists():
            # An out-of-order append cannot preserve global sort order. This rare compatibility
            # fallback rewrites; ordinary by-origin and operational updates take the bounded append path.
            old_frame = read_csv(pool_path, parse_dates=["cutoff"], float_precision="round_trip")
        if not old_frame.empty:
            frame = pd.concat([old_frame, frame], ignore_index=True)
        if frame.empty:
            if final:
                raise ValueError(empty_message)
            return None
        pool_path.parent.mkdir(parents=True, exist_ok=True)
        frame.sort_values(keys).to_csv(pool_path, index=False)
        if not final:
            checkpointed[pool_path] = len(records)
        write_summary(with_old=True)
        return returned_output

    # Progress: one line per origin (at most every PROGRESS_SECONDS), and the pool files learned so
    # far (at most every CHECKPOINT_SECONDS), so a long backtest can be inspected while it runs.
    # Neither changes the final files.
    total = len(schedule)
    shown_total = int(progress_total or total)  # a backtest run one origin at a time
    started = last_line = last_checkpoint = perf_counter()
    for position, item in enumerate(schedule.itertuples(index=False), start=1):
        origin_started = perf_counter()
        cutoff = pd.Timestamp(item.test_date)
        fold_id = int(getattr(item, "fold_id", position))
        if cutoff in retained_cutoffs:
            continue
        # The backend's stage 1 at this origin; it returns only the compact extracts stage 2 needs, so its
        # training frame and geometry objects are released before the larger risk states are allocated.
        origin = backend.stage1(prepared, item, cutoff, pool_workers, episode_cache)
        stage1_seconds = perf_counter() - origin_started
        if origin is None:
            continue
        task_values, labels, threshold = origin.tasks, origin.labels, origin.threshold
        nbrs, lag_groups, ys = origin.nbrs, origin.lag_groups, origin.ys
        kappa_record, quantile_labels = {}, {}
        distinct_exact = int(np.unique(np.concatenate(ys)).size) if len(ys) else 0
        ys, delta = round_targets(ys, pool_resolution)
        partition_options, summary_fields = origin.partition_options, origin.summary
        del origin
        credibility_started = perf_counter()
        kappa_origin, info = backend.credibility(ys, nbrs, groups=lag_groups)
        credibility_seconds = perf_counter() - credibility_started
        # Pool W and the untruncated H over the origins of this origin's
        # training window, in calendar order, then truncate once.
        window_days = int(item.training_days)
        kappa_history.append((cutoff, info["W"], info["H_raw"]))
        window = sorted((c, w, h) for c, w, h in kappa_history
                        if cutoff - pd.Timedelta(days=window_days) < c <= cutoff)
        kappa = pooled_kappa([(w, h) for _, w, h in window])
        stage2_started = perf_counter()
        STAGE2_TIMINGS.clear()
        partitions = backend.partitions(labels, ys, nbrs, kappa, workers=pool_workers, **partition_options)
        stage2_seconds = perf_counter() - stage2_started
        quantile_labels = {tau: part for tau, (part, _) in partitions.items()}
        labels = quantile_labels[0.5]
        kappa_record = {
            "kappa": float(kappa), "kappa_origin": float(kappa_origin),
            "kappa_W": info["W"], "kappa_H_raw": info["H_raw"],
            "kappa_window_days": window_days, "kappa_origins_pooled": len(window),
            "kappa_origins_with_W": int(sum(np.isfinite(w) for _, w, _ in window)),
            "kappa_origins_with_H": int(sum(np.isfinite(h) for _, _, h in window)),
            "kappa_estimable_at_origin": bool(info["estimable"]),
            "kappa_full_borrowing": bool(not np.isfinite(kappa)),
            **summary_fields,
            "pool_resolution": pool_resolution, "pool_resolution_step": delta,
            "pool_target_values_exact": distinct_exact,
            "pool_target_values": int(np.unique(np.concatenate(ys)).size) if len(ys) else 0,
            **{f"pools_q{tau:g}": int(part.max() + 1) for tau, part in quantile_labels.items()}}
        task_frame = pd.DataFrame(task_values, columns=["geo_value", "lag"])
        task_frame["pool"] = labels
        pool_sizes = task_frame.groupby("pool", observed=True).size()
        represented_tasks, pool_count = len(task_frame), int(pool_sizes.size)
        proportions = pool_sizes.to_numpy(float) / represented_tasks
        pool_shape = task_frame.groupby("pool", observed=True).agg(
            locations=("geo_value", "nunique"), lags=("lag", "nunique"), tasks=("lag", "size"))
        summaries.append({
            "fold": fold_id, "cutoff": cutoff, "represented_tasks": represented_tasks,
            "pool_count": pool_count,
            "effective_pool_count": float(1.0 / (proportions ** 2).sum()),
            "pools_multi_location_pct": float(100 * pool_shape.locations.gt(1).mean()),
            "pools_multi_lag_pct": float(100 * pool_shape.lags.gt(1).mean()),
            "pools_singleton_pct": float(100 * pool_shape.tasks.eq(1).mean()),
            "tasks_multi_location_pct": float(100 * pool_shape.loc[pool_shape.locations.gt(1), "tasks"].sum() / represented_tasks),
            "tasks_multi_lag_pct": float(100 * pool_shape.loc[pool_shape.lags.gt(1), "tasks"].sum() / represented_tasks),
            "tasks_singleton_pct": float(100 * pool_shape.loc[pool_shape.tasks.eq(1), "tasks"].sum() / represented_tasks),
            "threshold": float(threshold),
            "unrepresented_task_policy": "nearest lag in same location; nearest lag globally for new location",
            "pool_rule": REVROUTE_POOL_RULE,
            "small_pool_policy": (
                "if <10 rows, expand to the lags assigned to the fit; if still <10, use all fold rows "
                "with available target values"),
            "fallback_is_engineering_extension": True,
            **kappa_record})
        if stream_fresh:
            n_tasks = len(task_frame)
            median_frame = pd.DataFrame({
                "fold": fold_id, "cutoff": cutoff,
                "geo_value": task_frame.geo_value.astype(str).to_numpy(),
                "lag": task_frame.lag.to_numpy(int), "pool": np.asarray(labels, int),
                "threshold": float(threshold),
            })
            taus = list(quantile_labels)
            quantile_frame = pd.DataFrame({
                "fold": fold_id, "cutoff": cutoff,
                "geo_value": np.tile(median_frame.geo_value.to_numpy(), len(taus)),
                "lag": np.tile(median_frame.lag.to_numpy(), len(taus)),
                "pool": np.concatenate([np.asarray(quantile_labels[tau], int) for tau in taus]),
                "threshold": float(threshold), "tau": np.repeat(np.asarray(taus, float), n_tasks),
            })
            stream_frame(quantile_path, quantile_frame, quantile_keys)
            stream_current(quantile_frame, quantile_keys)
        else:
            for tau, part in quantile_labels.items():
                for (geo, lag), label in zip(task_values, part):
                    quantile_rows.append({"fold": fold_id, "cutoff": cutoff, "geo_value": str(geo),
                                          "lag": int(lag), "pool": int(label),
                                          "threshold": float(threshold), "tau": float(tau)})
        now = perf_counter()
        if now - last_line >= PROGRESS_SECONDS or position == total:
            last_line = now
            detail = (f"; pools at the median {pool_count}, kappa {kappa_record['kappa']:.3g}, "
                      f"distinct targets {kappa_record['pool_target_values']}")
            print(f"RevRoute pools: origin {position} of {shown_total} ({cutoff.date()}): "
                  f"{represented_tasks} tasks{detail}; {now - origin_started:.0f} s "
                  f"(total {(now - started) / 60:.1f} min)", flush=True)
            if now - origin_started >= TIMING_SECONDS:
                print(stage_timing(cutoff, stage1_seconds, credibility_seconds, stage2_seconds,
                                   {tau: stats for tau, (_, stats) in partitions.items()}, STAGE2_TIMINGS),
                      flush=True)
        if now - last_checkpoint >= CHECKPOINT_SECONDS and position < total:
            last_checkpoint = now
            write(final=False)
    return write(final=True)
