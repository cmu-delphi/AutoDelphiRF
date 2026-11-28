"""Stage 3: RevRoute task pooling, with no estimator implementation.

RevRoute ends at a prospective ``(location, lag) -> pool`` assignment for
each retraining origin.  The following model-training stage sends those pools
to the installed DelphiRF package.  Keeping this module estimator-free makes
it impossible to accidentally label a Python quantile regression as DelphiRF.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .bv_pinball import (QUANTILE_LEVELS, quantile_adaptive_partitions, cdf_credibility, pooled_kappa,
                         revision_targets)
from .clustering import enforce_minimum_pool_rows, sparse_task_pooling, structural_candidates
from ...core.history import rolling_completed_training
from ...core.defaults import REVROUTE_POOL_RULES, provisional_column
from ...core.io import read_csv

#: Second-stage pooling rules. ``min_rows`` is RevRoute's minimum pool size (``min_pool_rows``);
#: ``quantile_adaptive`` is the quantile-specific bias--variance rule of :mod:`.bv_pinball`.
POOL_RULES = REVROUTE_POOL_RULES

#: Per-quantile pool file written next to ``revroute_pools.csv`` by the ``quantile_adaptive`` rule.
QUANTILE_POOLS_FILE = "revroute_pools_by_quantile.csv"


def learn_task_pools(prepared: pd.DataFrame, schedule: pd.DataFrame, output: Path,
                     *, min_pool_rows: int, preserve_existing: bool = False,
                     pool_rule: str = "min_rows", pool_workers: int = 1) -> Path:
    """Learn RevRoute pools independently at every scheduled origin.

    Operational updates must retain the routing decision issued at an earlier
    origin.  New raw releases can add test tasks to that origin, but they must
    not silently relabel its pools and thereby attach an old model filename to
    a different collection of tasks.

    ``min_pool_rows`` > 0 merges each pool with fewer training rows into its
    nearest neighbouring pool (``enforce_minimum_pool_rows``); 0 keeps the
    similarity pools unchanged.

    ``pool_rule="quantile_adaptive"`` replaces that step with BV-Pinball-Q
    (:mod:`.bv_pinball`; ``min_pool_rows`` is then not used): one partition per
    quantile level, written to ``revroute_pools_by_quantile.csv`` (one row per
    task and quantile, column ``tau``), whose path is returned for DelphiRF
    training. ``revroute_pools.csv`` then holds the median (tau = 0.5)
    partition, one row per task, for the pool summaries and assessments. The
    credibility statistics of every origin are kept in the pool summary
    (``kappa_W``, ``kappa_H_raw``) so that a later single-origin update pools
    them over the same training window. ``pool_workers`` runs the quantiles in
    that many processes; the pools do not depend on it.
    """
    if pool_rule not in POOL_RULES:
        raise ValueError(f"pool_rule must be one of {POOL_RULES}, got {pool_rule!r}")
    quantile_rule = pool_rule == "quantile_adaptive"
    output = Path(output)
    quantile_path = output.with_name(QUANTILE_POOLS_FILE)
    old_quantile = (read_csv(quantile_path, parse_dates=["cutoff"])
                    if quantile_rule and preserve_existing and quantile_path.exists()
                    else pd.DataFrame())
    old = (read_csv(output, parse_dates=["cutoff"]) if preserve_existing and output.exists()
           else pd.DataFrame())
    summary_path = output.with_name("revroute_pool_summary.csv")
    old_summary = (read_csv(summary_path, parse_dates=["cutoff"])
                   if preserve_existing and summary_path.exists() else pd.DataFrame())
    retained_cutoffs = set(pd.to_datetime(old.get("cutoff", pd.Series(dtype="datetime64[ns]"))))
    rows, summaries, quantile_rows = [], [], []
    # (cutoff, W, H_raw) of every origin with credibility statistics, for the pooled kappa.
    kappa_history = []
    if quantile_rule and not old_summary.empty and {"kappa_W", "kappa_H_raw"}.issubset(old_summary):
        kept = old_summary.dropna(subset=["kappa_W", "kappa_H_raw"])
        kappa_history = [(pd.Timestamp(c), float(w), float(h)) for c, w, h in
                         zip(kept.cutoff, kept.kappa_W, kept.kappa_H_raw)]
    for position, item in enumerate(schedule.itertuples(index=False), start=1):
        cutoff = pd.Timestamp(item.test_date)
        fold_id = int(getattr(item, "fold_id", position))
        if cutoff in retained_cutoffs:
            continue
        training = rolling_completed_training(prepared, cutoff, int(item.training_days))
        # Trajectories and the stage term use the transformed releases Z_itl on
        # the same smoothing level as the target Z*_it (Eqs. 3.5-3.6).
        built = sparse_task_pooling(
            training, int(item.target_lag), target_column=str(item.target_column),
            value_column=provisional_column(item.target_column),
            train_genuine_events_only=True)
        if built is None:
            continue
        geometry, labels, threshold, _, prototypes = built
        kappa_record, quantile_labels = {}, {}
        if quantile_rule:
            ys = revision_targets(training, int(item.target_lag), prototypes,
                                  target_column=str(item.target_column),
                                  value_column=provisional_column(item.target_column))
            nbrs = [np.asarray(structural_candidates(geometry, i), int)
                    for i in range(len(geometry.tasks))]
            kappa_origin, info = cdf_credibility(ys, nbrs)
            # Pool W and the untruncated H over the origins of this origin's
            # training window, in calendar order, then truncate once.
            window_days = int(item.training_days)
            kappa_history.append((cutoff, info["W"], info["H_raw"]))
            window = sorted((c, w, h) for c, w, h in kappa_history
                            if cutoff - pd.Timedelta(days=window_days) < c <= cutoff)
            kappa = pooled_kappa([(w, h) for _, w, h in window])
            partitions = quantile_adaptive_partitions(labels, ys, nbrs, kappa, workers=pool_workers)
            quantile_labels = {tau: part for tau, (part, _) in partitions.items()}
            labels = quantile_labels[0.5]
            kappa_record = {
                "kappa": float(kappa), "kappa_origin": float(kappa_origin),
                "kappa_W": info["W"], "kappa_H_raw": info["H_raw"],
                "kappa_window_days": window_days, "kappa_origins_pooled": len(window),
                "kappa_full_borrowing": bool(not np.isfinite(kappa)),
                **{f"pools_q{tau:g}": int(part.max() + 1) for tau, part in quantile_labels.items()}}
        elif min_pool_rows > 0:
            # Training rows per task are the completed episodes behind its
            # prototype, the same rows the pool's DelphiRF fit trains on.
            labels = enforce_minimum_pool_rows(
                geometry, labels, [len(rows) for rows in prototypes.rows], min_pool_rows)
        task_frame = pd.DataFrame(geometry.tasks, columns=["geo_value", "lag"])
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
            "small_pool_policy": "if <10 rows, expand to matching test lags; if still <10, use all fold rows with available target values",
            "fallback_is_engineering_extension": True,
            **kappa_record})
        for tau, part in quantile_labels.items():
            for (geo, lag), label in zip(geometry.tasks, part):
                quantile_rows.append({"fold": fold_id, "cutoff": cutoff, "geo_value": str(geo),
                                      "lag": int(lag), "pool": int(label),
                                      "threshold": float(threshold), "tau": float(tau)})
        for (geo, lag), label in zip(geometry.tasks, labels):
            rows.append({"fold": fold_id, "cutoff": cutoff, "geo_value": str(geo),
                         "lag": int(lag), "pool": int(label),
                         "threshold": float(threshold)})
    frame = pd.DataFrame(rows)
    if not old.empty:
        frame = pd.concat([old, frame], ignore_index=True)
    if frame.empty:
        raise ValueError("RevRoute could not learn any location-lag task pools")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values(["fold", "geo_value", "lag"]).to_csv(output, index=False)
    summary_frame = pd.DataFrame(summaries)
    if not old_summary.empty:
        summary_frame = pd.concat([old_summary, summary_frame], ignore_index=True)
    summary_frame.sort_values("fold").to_csv(summary_path, index=False)
    if not quantile_rule:
        return output
    quantile_frame = pd.DataFrame(quantile_rows)
    if not old_quantile.empty:
        quantile_frame = pd.concat([old_quantile, quantile_frame], ignore_index=True)
    if quantile_frame.empty:
        raise ValueError("BV-Pinball-Q could not learn any per-quantile task pools")
    quantile_frame.sort_values(["fold", "tau", "geo_value", "lag"]).to_csv(quantile_path, index=False)
    return quantile_path


__all__ = ["POOL_RULES", "QUANTILE_LEVELS", "QUANTILE_POOLS_FILE", "learn_task_pools"]
