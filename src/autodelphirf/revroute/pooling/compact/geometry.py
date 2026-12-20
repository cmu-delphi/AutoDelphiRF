"""Task geometry for location and reporting-lag pooling."""
from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from ....core.defaults import parse_genuine_event

# Shared with the reference backend (``revroute.pooling.shared``).
from ..shared.geometry import (EpisodeSummary, EpisodeSummaryCache, _exact_median, _positive_median,
                             _profile_statistics, _robust_scale, _suffix_medians,
                             _suffix_profile_statistics, _summarize_episode)  # noqa: F401


@dataclass
class TaskGeometry:
    tasks: list[tuple[str, int]]
    rows: list[np.ndarray]
    profiles: np.ndarray
    trajectories: list[np.ndarray]
    stages: np.ndarray
    component_scales: dict[str, float]
    distance: np.ndarray
    tree: np.ndarray | None
    gaps: np.ndarray
    candidates: list[int]
    selected_k: int
    labels: np.ndarray
    cache_stats: dict[str, int] = field(default_factory=dict)
    # The case table's ``target - provisional`` (one per case row, the positions ``rows`` index) and the
    # inputs it was built from, so ``bv_pinball.revision_targets`` need not rebuild the same table.
    case_revisions: np.ndarray | None = None
    case_key: tuple | None = None
    # Each case row's reference date (days since 1970-01-01, int32): the episodes of a task's rows, for the
    # support of a pool (unique location x reference date), read by opt-in selective Stage 2 only.
    case_days: np.ndarray | None = None


def build_task_geometry(training: pd.DataFrame, target_lag: int, *,
                        target_column="log_value_target_7dav",
                        value_column="log_value_7dav", baseline_column=None,
                        train_genuine_events_only=True,
                        episode_cache: EpisodeSummaryCache | None = None,
                        geometry_n_jobs: int = 1,
                        distance_backend: str = "prototypes", features: bool = True):
    """Build the three task prototypes from completed revision history only.

    A task is a location at one lag. Its prototypes, each a median over the
    task's episodes in the training window:

    - process profile: the MAD of the episode's day-to-day increments from the
      task's lag on (``_profile_statistics``), scaled across tasks by
      ``_robust_scale``;
    - curve: the spline's daily increments from the task's lag to the target lag;
    - stage: ``|target - baseline|`` over the task's cases.

    Rows: the cases -- which tasks exist, their rows and the stage term -- are
    genuine rows only (a record in the raw data at that lag, changed or not) when
    ``train_genuine_events_only``; the episodes the profile and the curve come
    from are the full daily-grid paths, carried-forward days included.

    The prototypes feed RevRoute's calibrated sparse search and coherence-
    preserving pooling (``clustering.sparse_task_pooling``); no dense
    all-pairs distance matrix is built.
    """
    if distance_backend != "prototypes":
        raise ValueError(f"unknown distance_backend: {distance_backend!r}; RevRoute builds "
                         "task prototypes only")
    part = task_summaries(training, target_lag, target_column=target_column, value_column=value_column,
                          baseline_column=baseline_column, train_genuine_events_only=train_genuine_events_only,
                          episode_cache=episode_cache, geometry_n_jobs=geometry_n_jobs, features=features)
    if part is None:
        return None
    geometry = assemble_task_geometry([part])
    if geometry is not None:
        geometry.case_key = (id(training), len(training), int(target_lag), target_column, value_column,
                             bool(train_genuine_events_only))
    return geometry


def task_summaries(training: pd.DataFrame, target_lag: int, *, target_column="log_value_target_7dav",
                   value_column="log_value_7dav", baseline_column=None, train_genuine_events_only=True,
                   episode_cache: EpisodeSummaryCache | None = None, geometry_n_jobs: int = 1,
                   features: bool = True):
    """The per-task part of ``build_task_geometry`` for the locations in ``training``: tasks (sorted by
    location and lag), each task's rows in the case table, raw profiles, curves, stages, and the case
    table's revisions. Every quantity is computed within one location (its episodes, its cases), so the
    summaries of a frame are those of its locations in any larger frame; None when it has no task.

    ``features=False`` (stage 1 skipped, ``AUTODELPHIRF_STAGE1=skip``): tasks, rows, revisions and
    reference days only -- no episode summaries, profiles, curves or stages (zero placeholders), which
    only stage 1 uses. Every case with a finite provisional value and target is kept; with the features,
    a case is kept when its episode's summary holds its lag, which for a case with finite values is
    always so (the case's lag and the target lag are two points of the episode)."""
    target_lag = int(target_lag)
    required = {"geo_value", "reference_date", "report_date", "lag", value_column, target_column}
    if required.difference(training.columns):
        return None
    cases = training[(training.lag < target_lag)].copy()
    if train_genuine_events_only and "genuine_event" in cases:
        cases = cases[parse_genuine_event(cases.genuine_event,
                                          source="training genuine_event")]
    cases = cases.dropna(subset=[value_column, target_column]).drop_duplicates(
        ["geo_value", "reference_date", "lag"], keep="last").reset_index(drop=True)
    if cases.empty:
        return None
    baseline_column = baseline_column or ("Null" if "Null" in cases else value_column)
    if not features:     # stage 2 only: no episodes needed
        return _summaries_without_features(cases, target_column, value_column)
    source = training[training.lag <= target_lag].dropna(subset=[value_column])
    cache = episode_cache if episode_cache is not None else EpisodeSummaryCache()
    target_values = (cases.groupby(["geo_value", "reference_date"], observed=True,
                                   sort=False)[target_column].first())
    # Episodes: each (location, reference date) group's rows in frame order, groups in first-appearance
    # order -- the groups and arrays of ``source.groupby(..., sort=False)``, sliced from one stable sort.
    episode_group = source.groupby(["geo_value", "reference_date"], observed=True, sort=False)
    code = episode_group.ngroup().to_numpy()
    keep = np.flatnonzero(code >= 0)
    by_episode = keep[np.argsort(code[keep], kind="stable")]
    bounds = np.r_[0, np.flatnonzero(np.diff(code[by_episode])) + 1, len(by_episode)]
    geo_all = source["geo_value"].to_numpy(); ref_all = source["reference_date"].to_numpy()
    lag_all = source["lag"].to_numpy(float); value_all = source[value_column].to_numpy(float)
    requests = []
    for b in range(len(bounds) - 1):
        rows = by_episode[bounds[b]:bounds[b + 1]]
        key = (geo_all[rows[0]], pd.Timestamp(ref_all[rows[0]]))
        episode_key = (str(key[0]), pd.Timestamp(key[1]), target_lag, value_column)
        target_value = target_values.get(key, np.nan)
        requests.append((episode_key, lag_all[rows], value_all[rows], float(target_value), target_lag))
    cache.populate(requests, n_jobs=geometry_n_jobs)
    stage_gap = np.abs(cases[target_column].to_numpy() - cases[baseline_column].to_numpy())
    tasks, rowsets, raw_profiles, trajectories, stages = _task_medians(
        cases, cache, target_lag, value_column, stage_gap, [r[0] for r in requests])
    if not tasks:
        return None
    return {"tasks": tasks, "rows": rowsets, "raw_profiles": raw_profiles, "trajectories": trajectories,
            "stages": stages, "case_revisions": (cases[target_column] - cases[value_column]).to_numpy(float),
            "case_days": pd.to_datetime(cases.reference_date).to_numpy().astype("datetime64[D]").astype(np.int32)}


def _summaries_without_features(cases, target_column, value_column):
    """``task_summaries(..., features=False)``: tasks in (location, lag) groupby order, each with its rows
    with a finite provisional value and target in frame order (as ``_task_medians`` orders them), and zero
    placeholder features."""
    kept_mask = (np.isfinite(cases[value_column].to_numpy(float)) & np.isfinite(cases[target_column].to_numpy(float))
                 & np.isfinite(cases["lag"].to_numpy(float)))
    gid = cases.groupby(["geo_value", "lag"], observed=True, sort=True).ngroup().to_numpy()
    rows_in = np.flatnonzero((gid >= 0) & kept_mask)
    kept = rows_in[np.argsort(gid[rows_in], kind="stable")]
    if not len(kept):
        return None
    starts = np.r_[0, np.flatnonzero(np.diff(gid[kept])) + 1, len(kept)]
    geo_col = cases["geo_value"].to_numpy(); lag_col = cases["lag"].to_numpy()
    tasks = [(str(geo_col[kept[a]]), int(lag_col[kept[a]])) for a in starts[:-1]]
    rowsets = [kept[a:b].astype(int) for a, b in zip(starts[:-1], starts[1:])]
    n = len(tasks)
    return {"tasks": tasks, "rows": rowsets, "raw_profiles": [np.zeros(1)] * n,
            "trajectories": [np.zeros(0)] * n, "stages": [0.0] * n,
            "case_revisions": (cases[target_column] - cases[value_column]).to_numpy(float),
            "case_days": pd.to_datetime(cases.reference_date).to_numpy().astype("datetime64[D]").astype(np.int32)}


def _episode_arrays(cache, keys, target_lag):
    """Each episode's summary as arrays indexed by start lag: (summary, increments, profiles, present).
    A summary's curve at lag l is ``increments[l:L]`` (the spline increments from l on: every lag's curve
    is a suffix of the first one's) and its profile ``profiles[l]``; ``present[l]`` marks the lags it has.
    Kept on ``cache`` for the episodes of the latest call, rebuilt only for a summary that is new."""
    previous = getattr(cache, "_compact_arrays", {})
    current = {}
    for key in keys:
        summary = cache.get(key)
        if summary is None:
            continue
        hit = previous.get(key)
        if hit is not None and hit[0] is summary:
            current[key] = hit
            continue
        lags = sorted(summary.profiles)
        width = len(summary.profiles[lags[0]]) if lags else 0
        increments = np.full(target_lag, np.nan)
        profiles = np.full((target_lag, width), np.nan)
        present = np.zeros(target_lag, bool)
        if lags:
            start = lags[0]
            curve = summary.trajectories[start]
            if len(curve) != target_lag - start:
                raise ValueError("an episode curve does not end at the target lag")
            increments[start:] = curve
            for lag in lags:
                profiles[lag] = summary.profiles[lag]; present[lag] = True
        current[key] = (summary, increments, profiles, present)
    cache._compact_arrays = current
    return current


def _task_medians(cases, cache, target_lag, value_column, stage_gap, episode_keys):
    """Per task (location, lag; in groupby order), its rows whose episode summary has its lag (in frame
    order), and the medians of their profiles, curves and stage gaps: the values of one ``np.median(
    np.vstack(...), axis=0)`` per task. Tasks of one lag with the same number of rows are stacked and
    reduced along that axis (the same order statistics, the same mean of the middle two)."""
    arrays = _episode_arrays(cache, episode_keys, target_lag)
    keys = [k for k in episode_keys if k in arrays]
    grouped = cases.groupby(["geo_value", "lag"], observed=True, sort=True)
    gid = grouped.ngroup().to_numpy()
    rows_in = np.flatnonzero(gid >= 0)
    order = rows_in[np.argsort(gid[rows_in], kind="stable")]
    if not len(order) or not keys:
        return [], [], [], [], []
    starts = np.r_[0, np.flatnonzero(np.diff(gid[order])) + 1]
    geo_col = cases["geo_value"].to_numpy(); lag_col = cases["lag"].to_numpy()
    group_keys = [(str(geo_col[r]), int(lag_col[r])) for r in order[starts]]
    increments = np.stack([arrays[k][1] for k in keys])
    profile_table = np.stack([arrays[k][2] for k in keys])
    present = np.stack([arrays[k][3] for k in keys])
    index = pd.MultiIndex.from_arrays([pd.Index([k[0] for k in keys], dtype=object),
                                       pd.DatetimeIndex([k[1] for k in keys])])
    episode = index.get_indexer(pd.MultiIndex.from_arrays([
        pd.Index(cases["geo_value"].astype(str).to_numpy(), dtype=object),
        pd.DatetimeIndex(cases["reference_date"])]))
    lag_int = np.asarray(lag_col, np.int64)
    ok = episode >= 0
    ok[ok] = present[episode[ok], lag_int[ok]]
    kept = order[ok[order]]                       # valid rows, by task, frame order within a task
    counts = np.bincount(gid[kept], minlength=len(starts))
    tasks_present = np.flatnonzero(counts > 0)
    if not len(tasks_present):
        return [], [], [], [], []
    first_row = np.r_[0, np.cumsum(counts)[:-1]]
    kept_episode = episode[kept]
    kept_profiles = profile_table[kept_episode, lag_int[kept]]
    n = len(tasks_present)
    med_profile = np.empty((n, profile_table.shape[2])); med_stage = np.empty(n)
    trajectories = [None] * n
    task_lag = np.array([group_keys[g][1] for g in tasks_present], np.int64)
    k_of = counts[tasks_present]
    for lag in np.unique(task_lag):
        for k in np.unique(k_of[task_lag == lag]):
            at = np.flatnonzero((task_lag == lag) & (k_of == k))
            idx = first_row[tasks_present[at]][:, None] + np.arange(k)[None, :]
            med_profile[at] = np.median(kept_profiles[idx], axis=1)
            med_stage[at] = np.median(stage_gap[kept[idx]], axis=1)
            curves = np.median(increments[kept_episode[idx], lag:], axis=1)
            for j, i in enumerate(at):
                trajectories[i] = curves[j]
    tasks = [group_keys[g] for g in tasks_present]
    rowsets = [kept[first_row[g]:first_row[g] + counts[g]].astype(int) for g in tasks_present]
    raw_profiles = [med_profile[i] for i in range(n)]
    stages = [float(v) for v in med_stage]
    return tasks, rowsets, raw_profiles, trajectories, stages


def assemble_task_geometry(parts) -> TaskGeometry | None:
    """One ``TaskGeometry`` from the task summaries of disjoint sets of locations (``task_summaries``).

    Tasks are put in (location, lag) order -- the order one summary of all locations together gives --
    with each task's rows re-based into the concatenated case revisions; the process profiles are then
    scaled across all tasks (``_robust_scale``), as for one frame."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    tasks, rowsets, raw_profiles, trajectories, stages, revisions, days = [], [], [], [], [], [], []
    offset = 0
    for part in parts:
        tasks += part["tasks"]
        rowsets += [rows + offset for rows in part["rows"]]
        raw_profiles += part["raw_profiles"]
        trajectories += part["trajectories"]
        stages += part["stages"]
        revisions.append(part["case_revisions"])
        days.append(part.get("case_days"))
        offset += len(part["case_revisions"])
    # One frame's tasks are already in its groupby order. Several frames' tasks are sorted by (location
    # text, lag): the groupby order of text locations (``PreparedChunks`` reads locations as text).
    order = sorted(range(len(tasks)), key=lambda i: tasks[i]) if len(parts) > 1 else list(range(len(tasks)))
    if order != list(range(len(tasks))):
        tasks = [tasks[i] for i in order]; rowsets = [rowsets[i] for i in order]
        raw_profiles = [raw_profiles[i] for i in order]; trajectories = [trajectories[i] for i in order]
        stages = [stages[i] for i in order]
    raw_profiles = np.vstack(raw_profiles)
    scaled = [_robust_scale(raw_profiles[:, j]) for j in range(raw_profiles.shape[1])]
    kept = [j for j, (_, scale) in enumerate(scaled) if scale is not None]
    if kept:
        profiles = np.column_stack([(raw_profiles[:, j] - scaled[j][0]) / scaled[j][1]
                                    for j in kept])
    else:
        profiles = np.zeros((len(raw_profiles), 1))
    n = len(tasks)
    return TaskGeometry(tasks, rowsets, profiles, trajectories,
                        np.asarray(stages), {}, np.empty((0, 0)), None,
                        np.array([]), [], 0, np.zeros(n, int),
                        case_revisions=np.concatenate(revisions), case_key=None,
                        case_days=np.concatenate(days) if all(d is not None for d in days) else None)


__all__ = ["EpisodeSummaryCache", "TaskGeometry", "assemble_task_geometry", "build_task_geometry",
           "task_summaries"]
