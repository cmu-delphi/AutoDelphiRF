"""Method dispatcher for the end-to-end workflow."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
import warnings

import pandas as pd

from ..core.defaults import LEGACY_REVROUTE_POOL_RULE
from ..models.delphirf_backend import train_delphirf, warn_incomplete
from ..models.registry import DELPHIRF_METHODS
from ..models.revroute_delphirf import (PRIMARY_METHODS, PRIMARY_METHOD_ID,
                                        prepare_revroute_delphirf)


def train_requested_delphirf(config, prepared: pd.DataFrame, schedule: pd.DataFrame,
                             methods: tuple[str, ...], output: Path, *,
                             model_dir: Path | None = None, model_mode: str = "train",
                             issued_forecasts: Path | None = None,
                             unresolved_only: bool = False, save_models: bool = True):
    """Resolve requested model adapters, then execute one shared backend run."""
    unknown = set(methods).difference(DELPHIRF_METHODS)
    if unknown:
        raise ValueError(f"not DelphiRF methods: {sorted(unknown)}")
    pools = None
    if (getattr(config, "backtest_by_origin", False) and model_mode == "train"
            and not unresolved_only and issued_forecasts is None
            and any(method in PRIMARY_METHODS for method in methods)):
        return _train_by_origin(config, prepared, schedule, methods, output, model_dir=model_dir,
                                save_models=save_models)
    if any(method in PRIMARY_METHODS for method in methods):
        pool_options = ({"preserve_existing": True} if model_mode != "train" else {})
        pools = prepare_revroute_delphirf(
            prepared, schedule, output, min_pool_rows=config.revroute_min_pool_rows,
            # A config object without the field predates it: keep its rule.
            pool_rule=getattr(config, "revroute_pool_rule", LEGACY_REVROUTE_POOL_RULE),
            pool_workers=getattr(config, "revroute_pool_workers", 1),
            pool_resolution=getattr(config, "revroute_pool_resolution", 0.0), **pool_options)
    persistence = {"save_models": save_models}
    if model_dir is not None:
        persistence["model_dir"] = model_dir
    if model_mode != "train":
        persistence["model_mode"] = model_mode
    if issued_forecasts is not None:
        persistence["issued_forecasts"] = issued_forecasts
    if unresolved_only:
        persistence["unresolved_only"] = True
    path, seconds, provenance = train_delphirf(
        config, prepared, schedule,
        {method: DELPHIRF_METHODS[method] for method in methods}, output, pools=pools,
        **persistence)
    if any(method in PRIMARY_METHODS for method in methods):
        provenance["primary_method_id"] = PRIMARY_METHOD_ID
    return path, seconds, provenance


def _pool_options(config) -> dict:
    return {"min_pool_rows": config.revroute_min_pool_rows,
            # A config object without the field predates it: keep its rule.
            "pool_rule": getattr(config, "revroute_pool_rule", LEGACY_REVROUTE_POOL_RULE),
            "pool_workers": getattr(config, "revroute_pool_workers", 1),
            "pool_resolution": getattr(config, "revroute_pool_resolution", 0.0)}


def _train_by_origin(config, prepared: pd.DataFrame, schedule: pd.DataFrame,
                     methods: tuple[str, ...], output: Path, *, model_dir: Path | None = None,
                     save_models: bool = True):
    """Backtest one origin at a time: its pools, its DelphiRF fits, its predictions, then the next.

    Each origin's pools are learned keeping every earlier origin's (as an update does), and its
    models are fitted alone (``--fold``), so pools, models and predictions are the same as in a
    run of all origins at once. Each origin's predictions and side files are kept in
    ``OUTPUT.by_origin``; at the end they are stitched in origin order into ``OUTPUT`` and its
    side files, as a run of all origins writes them. Costs one R start per origin.
    """
    output = Path(output)
    origin_dir = Path(str(output) + ".by_origin")
    origin_dir.mkdir(parents=True, exist_ok=True)
    labels = {method: DELPHIRF_METHODS[method] for method in methods}
    total, seconds, parts, provenances = len(schedule), 0.0, [], []
    started = perf_counter()
    # Episode summaries carried from origin to origin (reused only for byte-identical inputs).
    from ..revroute.pooling.geometry import EpisodeSummaryCache
    episode_cache = EpisodeSummaryCache(rolling=True)
    for k in range(total):
        began = perf_counter()
        current_pools = origin_dir / f"origin_{k + 1:03d}.pools.csv"
        pools = prepare_revroute_delphirf(prepared, schedule.iloc[:k + 1], output,
                                          preserve_existing=k > 0, progress_total=total,
                                          episode_cache=episode_cache, current_output=current_pools,
                                          **_pool_options(config))
        pooled = perf_counter() - began
        part = origin_dir / f"origin_{k + 1:03d}.csv.gz"
        try:
            with warnings.catch_warnings():  # reported once, for all origins, below
                warnings.simplefilter("ignore", RuntimeWarning)
                _, fit_seconds, provenance = train_delphirf(
                    config, prepared, schedule.iloc[[k]].assign(fold_id=k + 1), labels, part,
                    pools=pools, model_dir=model_dir, latest_fold=total, origin_dir=origin_dir,
                    save_models=save_models)
        finally:
            current_pools.unlink(missing_ok=True)
        seconds += fit_seconds
        parts.append(part); provenances.append(provenance)
        print(f"Origin {k + 1} of {total} ({pd.Timestamp(schedule.test_date.iloc[k]).date()}): "
              f"pools {pooled / 60:.1f} min, DelphiRF {fit_seconds / 60:.1f} min; predictions "
              f"{part} (total {(perf_counter() - started) / 60:.1f} min)", flush=True)
    for suffix in ("", ".fold_seconds.csv", ".fit_failures.csv", ".dropped_test_rows.csv"):
        _stitch([Path(str(part) + suffix) for part in parts], Path(str(output) + suffix))
    provenance = dict(provenances[-1])
    fit_failures = [row for p in provenances for row in (p.get("fit_failures") or [])]
    by_reason = {}
    for p in provenances:
        for reason, count in (p.get("dropped_test_rows_by_reason") or {}).items():
            by_reason[reason] = by_reason.get(reason, 0) + int(count)
    prediction_failures = sum(int(p.get("fit_failure_count", 0)) for p in provenances)
    provenance.update(
        fit_failure_count=prediction_failures,
        train_only_failure_count=sum(int(p.get("train_only_failure_count", 0)) for p in provenances),
        fit_failures=fit_failures,
        fit_status="partial_failure" if prediction_failures else "complete",
        dropped_test_row_count=sum(int(p.get("dropped_test_row_count", 0)) for p in provenances),
        dropped_test_rows_by_reason=by_reason,
        fitting_seconds_total=sum(float(p.get("fitting_seconds_total", 0)) for p in provenances),
        fit_failures_file=str(output) + ".fit_failures.csv",
        dropped_test_rows_file=str(output) + ".dropped_test_rows.csv",
        fold_seconds_file=str(output) + ".fold_seconds.csv",
        training_log_file=[p.get("training_log_file") for p in provenances],
        backtest_by_origin=True, by_origin_dir=str(origin_dir))
    Path(str(output) + ".provenance.json").write_text(json.dumps(provenance, indent=2, default=str))
    warn_incomplete(provenance, output)
    provenance["primary_method_id"] = PRIMARY_METHOD_ID
    return output, seconds, provenance


def _stitch(sources: list[Path], target: Path) -> None:
    """Concatenate CSV files in order, as text: every value is written as R wrote it."""
    frames = [pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
              for path in sources if path.is_file()]
    frames = [frame for frame in frames if len(frame.columns)]
    if not frames:
        return
    columns = list(dict.fromkeys(column for frame in frames for column in frame.columns))
    combined = pd.concat([frame.reindex(columns=columns, fill_value="") for frame in frames],
                         ignore_index=True)
    combined.to_csv(target, index=False, compression="gzip" if target.suffix == ".gz" else None)


__all__ = ["DELPHIRF_METHODS", "train_requested_delphirf"]
