"""Stage 3: RevRoute task pooling, with no estimator implementation.

RevRoute ends at a prospective ``(location, lag) -> pool`` assignment for
each retraining origin.  The following model-training stage sends those pools
to the installed DelphiRF package.  Keeping this module estimator-free makes
it impossible to accidentally label a Python quantile regression as DelphiRF.
"""
from __future__ import annotations

from .. import plan as _ref   # definitions identical to the reference module are taken from it
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from .bv_pinball import (QUANTILE_LEVELS, quantile_adaptive_partitions, cdf_credibility, pooled_kappa,
                         revision_targets, round_targets, stage2_initiator_episodes, task_episode_keys)
from .clustering import LagNeighbours, enforce_minimum_pool_rows, sparse_task_pooling
from .geometry import EpisodeSummaryCache, assemble_task_geometry, task_summaries
from ....core.history import rolling_completed_training
from ....core.defaults import (DEFAULT_REVROUTE_POOL_RESOLUTION, DEFAULT_REVROUTE_POOL_RULE, REVROUTE_POOL_RULES,
                              check_pool_resolution, provisional_column)
from ....core.io import read_csv

#: Second-stage pooling rules. ``min_rows`` is RevRoute's minimum pool size (``min_pool_rows``);
#: ``quantile_adaptive`` is the quantile-specific bias--variance rule of :mod:`.bv_pinball`.
POOL_RULES = REVROUTE_POOL_RULES

#: Per-quantile pool file written next to ``revroute_pools.csv`` by the ``quantile_adaptive`` rule.
QUANTILE_POOLS_FILE = _ref.QUANTILE_POOLS_FILE

#: Append a later origin's rows to preserved pool files instead of rewriting them (same files).
APPEND_PRESERVED = _ref.APPEND_PRESERVED
#: Seconds between progress lines, and between checkpoint writes of the pool files, during a backtest.
PROGRESS_SECONDS = _ref.PROGRESS_SECONDS
CHECKPOINT_SECONDS = _ref.CHECKPOINT_SECONDS


def learn_task_pools(prepared: pd.DataFrame, schedule: pd.DataFrame, output: Path,
                     *, min_pool_rows: int, preserve_existing: bool = False,
                     pool_rule: str = DEFAULT_REVROUTE_POOL_RULE, pool_workers: int = 1,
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

    ``min_pool_rows`` > 0 merges each pool with fewer training rows into its
    nearest neighbouring pool (``enforce_minimum_pool_rows``); 0 keeps the
    similarity pools unchanged.

    ``min_pool_rows`` applies only with ``pool_rule="min_rows"``.

    ``pool_rule="quantile_adaptive"`` (the default) replaces that step with
    BV-Pinball-Q (:mod:`.bv_pinball`; ``min_pool_rows`` is then not used): one partition per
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
    if pool_rule not in POOL_RULES:
        raise ValueError(f"pool_rule must be one of {POOL_RULES}, got {pool_rule!r}")
    quantile_rule = pool_rule == "quantile_adaptive"
    pool_resolution = check_pool_resolution(pool_resolution)
    output = Path(output)
    quantile_path = output.with_name(QUANTILE_POOLS_FILE)
    current_output = Path(current_output) if current_output is not None else None
    # The task-level pool file: per quantile under the quantile rule (its tau = 0.5 rows are the median
    # pools), else one partition in ``output``.
    pool_path = quantile_path if quantile_rule else output
    median_keys, quantile_keys = ["fold", "geo_value", "lag"], ["fold", "tau", "geo_value", "lag"]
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
    if quantile_rule and not old_summary.empty:
        # W and H are pooled across origins, so every origin must use the same targets.
        recorded = set(old_summary.get("pool_resolution", pd.Series(0.0, index=old_summary.index))
                       .fillna(0.0).astype(float))
        if recorded and recorded != {pool_resolution}:
            raise ValueError(f"pool_resolution {pool_resolution:g} differs from the "
                             f"{sorted(recorded)} recorded by earlier origins")
    rows, summaries, quantile_rows = [], [], []
    # Episode summaries carried from origin to origin; reused only for byte-identical episode inputs.
    # A caller running one origin per call (backtest_by_origin) passes the same cache every time.
    episode_cache = episode_cache if episode_cache is not None else EpisodeSummaryCache(rolling=True)
    # (cutoff, W, H_raw) of every origin with credibility statistics, for the pooled kappa.
    kappa_history = []
    if quantile_rule and not old_summary.empty and {"kappa_W", "kappa_H_raw"}.issubset(old_summary):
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
        pool file is written: the per-quantile file (``pool_path``) under the quantile rule, else
        ``revroute_pools.csv``; the summary is written after it, as the completion marker."""
        records, keys = (quantile_rows, quantile_keys) if quantile_rule else (rows, median_keys)
        empty_message = ("BV-Pinball-Q could not learn any per-quantile task pools" if quantile_rule
                         else "RevRoute could not learn any location-lag task pools")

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
    # ``prepared`` may be a compact.chunks.PreparedChunks: the triangle read location chunk by location chunk.
    chunked = hasattr(prepared, "chunks") and not isinstance(prepared, pd.DataFrame)
    started = last_line = last_checkpoint = perf_counter()
    for position, item in enumerate(schedule.itertuples(index=False), start=1):
        origin_started = perf_counter()
        cutoff = pd.Timestamp(item.test_date)
        fold_id = int(getattr(item, "fold_id", position))
        if cutoff in retained_cutoffs:
            continue
        summary_options = dict(target_column=str(item.target_column),
                               value_column=provisional_column(item.target_column),
                               train_genuine_events_only=True)
        if chunked:
            # Location chunks, each reduced to its task summaries before the next is read: the
            # summaries are computed within a location, so they are those of the whole triangle.
            training = None
            # A chunk may hold only part of each location's history (the chunked backtest's slice);
            # its scales are then measured from the releases it was given (core.log_scale).
            releases = prepared.releases_at(cutoff)
            prototypes = assemble_task_geometry([
                task_summaries(rolling_completed_training(chunk, cutoff, int(item.training_days),
                                                          releases),
                               int(item.target_lag), episode_cache=EpisodeSummaryCache(), **summary_options)
                for chunk in prepared.chunks()])
            built = sparse_task_pooling(None, int(item.target_lag), workers=pool_workers,
                                        prototypes=prototypes) if prototypes is not None else None
        else:
            training = rolling_completed_training(prepared, cutoff, int(item.training_days))
            # Trajectories and the stage term use the transformed releases Z_itl on
            # the same smoothing level as the target Z*_it (Eqs. 3.5-3.6).
            built = sparse_task_pooling(training, int(item.target_lag), workers=pool_workers,
                                        episode_cache=episode_cache, **summary_options)
        if built is None:
            continue
        geometry, labels, threshold, _, prototypes = built
        task_values = geometry.tasks
        kappa_record, quantile_labels = {}, {}
        if quantile_rule:
            if chunked:  # the case revisions came with the chunks' summaries
                ys = [prototypes.case_revisions[rows] for rows in prototypes.rows]
            else:
                ys = revision_targets(training, int(item.target_lag), prototypes,
                                      target_column=str(item.target_column),
                                      value_column=provisional_column(item.target_column))
            distinct_exact = int(np.unique(np.concatenate(ys)).size) if len(ys) else 0
            ys, delta = round_targets(ys, pool_resolution)
            # N_0 of every task, implicitly (LagNeighbours): nbrs[i] is structural_candidates(geometry, i).
            nbrs = LagNeighbours.from_geometry(geometry)
            lag_groups = geometry.lags
            # Opt-in selective Stage 2: each task's episodes, for the support of the pools.
            min_support = stage2_initiator_episodes()
            initiator = None
            if min_support is not None:
                if prototypes.case_days is None:
                    raise ValueError("selective Stage 2 needs the case reference dates of the task summaries")
                initiator = (task_episode_keys(geometry.tasks, prototypes.rows, prototypes.case_days), min_support)
            # Quantile pooling needs only these compact extracts. Drop the training frame and both
            # geometry objects before its much larger risk states are allocated.
            del training, prototypes, geometry
            kappa_origin, info = cdf_credibility(ys, nbrs, groups=lag_groups)
            # Pool W and the untruncated H over the origins of this origin's
            # training window, in calendar order, then truncate once.
            window_days = int(item.training_days)
            kappa_history.append((cutoff, info["W"], info["H_raw"]))
            window = sorted((c, w, h) for c, w, h in kappa_history
                            if cutoff - pd.Timedelta(days=window_days) < c <= cutoff)
            kappa = pooled_kappa([(w, h) for _, w, h in window])
            partitions = quantile_adaptive_partitions(labels, ys, nbrs, kappa, workers=pool_workers,
                                                      initiator=initiator)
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
                **({"stage2_initiator_episodes": float(min_support)} if min_support is not None else {}),
                "pool_resolution": pool_resolution, "pool_resolution_step": delta,
                "pool_target_values_exact": distinct_exact,
                "pool_target_values": int(np.unique(np.concatenate(ys)).size) if len(ys) else 0,
                **{f"pools_q{tau:g}": int(part.max() + 1) for tau, part in quantile_labels.items()}}
        elif min_pool_rows > 0:
            # Training rows per task are the completed episodes behind its
            # prototype, the same rows the pool's DelphiRF fit trains on.
            labels = enforce_minimum_pool_rows(
                geometry, labels, [len(rows) for rows in prototypes.rows], min_pool_rows)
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
            "pool_rule": pool_rule,
            "min_pool_rows": int(min_pool_rows) if not quantile_rule else 0,
            "small_pool_policy": (
                "if <10 rows, expand to the lags assigned to the fit; if still <10, use all fold rows "
                "with available target values" if quantile_rule else
                "if <10 rows, expand to matching test lags; if still <10, use all fold rows with "
                "available target values"),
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
            if not quantile_rule:
                stream_frame(output, median_frame, median_keys)
                stream_current(median_frame, median_keys)
            else:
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
            for (geo, lag), label in zip(task_values, labels if not quantile_rule else ()):
                rows.append({"fold": fold_id, "cutoff": cutoff, "geo_value": str(geo),
                             "lag": int(lag), "pool": int(label),
                             "threshold": float(threshold)})
        now = perf_counter()
        if now - last_line >= PROGRESS_SECONDS or position == total:
            last_line = now
            detail = (f"; pools at the median {pool_count}, kappa {kappa_record['kappa']:.3g}, "
                      f"distinct targets {kappa_record['pool_target_values']}"
                      if quantile_rule else f"; pools {pool_count}")
            print(f"RevRoute pools: origin {position} of {shown_total} ({cutoff.date()}): "
                  f"{represented_tasks} tasks{detail}; {now - origin_started:.0f} s "
                  f"(total {(now - started) / 60:.1f} min)", flush=True)
        if now - last_checkpoint >= CHECKPOINT_SECONDS and position < total:
            last_checkpoint = now
            write(final=False)
    return write(final=True)


__all__ = _ref.__all__
