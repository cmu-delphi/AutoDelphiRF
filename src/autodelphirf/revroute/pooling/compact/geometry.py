"""Task geometry for location and reporting-lag pooling."""
from __future__ import annotations

from .. import geometry as _ref   # definitions identical to the reference module are taken from it
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd


_robust_scale = _ref._robust_scale


_positive_median = _ref._positive_median


_exact_median = _ref._exact_median


_profile_statistics = _ref._profile_statistics

_suffix_medians = _ref._suffix_medians


_suffix_profile_statistics = _ref._suffix_profile_statistics


EpisodeSummary = _ref.EpisodeSummary


_summarize_episode = _ref._summarize_episode


EpisodeSummaryCache = _ref.EpisodeSummaryCache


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
                        distance_backend: str = "prototypes"):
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
                          episode_cache=episode_cache, geometry_n_jobs=geometry_n_jobs)
    if part is None:
        return None
    geometry = assemble_task_geometry([part])
    if geometry is not None:
        geometry.case_key = (id(training), len(training), int(target_lag), target_column, value_column,
                             bool(train_genuine_events_only))
    return geometry


def task_summaries(training: pd.DataFrame, target_lag: int, *, target_column="log_value_target_7dav",
                   value_column="log_value_7dav", baseline_column=None, train_genuine_events_only=True,
                   episode_cache: EpisodeSummaryCache | None = None, geometry_n_jobs: int = 1):
    """The per-task part of ``build_task_geometry`` for the locations in ``training``: tasks (sorted by
    location and lag), each task's rows in the case table, raw profiles, curves, stages, and the case
    table's revisions. Every quantity is computed within one location (its episodes, its cases), so the
    summaries of a frame are those of its locations in any larger frame; None when it has no task."""
    target_lag = int(target_lag)
    required = {"geo_value", "reference_date", "report_date", "lag", value_column, target_column}
    if required.difference(training.columns):
        return None
    cases = training[(training.lag < target_lag)].copy()
    if train_genuine_events_only and "genuine_event" in cases:
        cases = cases[cases.genuine_event.fillna(False).astype(bool)]
    cases = cases.dropna(subset=[value_column, target_column]).drop_duplicates(
        ["geo_value", "reference_date", "lag"], keep="last").reset_index(drop=True)
    if cases.empty:
        return None
    baseline_column = baseline_column or ("Null" if "Null" in cases else value_column)
    source = training[training.lag <= target_lag].dropna(subset=[value_column])
    cache = episode_cache if episode_cache is not None else EpisodeSummaryCache()
    target_values = (cases.groupby(["geo_value", "reference_date"], observed=True,
                                   sort=False)[target_column].first())
    requests = []
    for key, frame in source.groupby(["geo_value", "reference_date"], observed=True, sort=False):
        episode_key = (str(key[0]), pd.Timestamp(key[1]), target_lag, value_column)
        target_value = target_values.get(key, np.nan)
        requests.append((episode_key, frame.lag.to_numpy(float),
                         frame[value_column].to_numpy(float), float(target_value), target_lag))
    cache.populate(requests, n_jobs=geometry_n_jobs)
    tasks, rowsets, raw_profiles, trajectories, stages = [], [], [], [], []
    stage_gap = np.abs(cases[target_column].to_numpy() - cases[baseline_column].to_numpy())
    for (geo, lag), frame in cases.groupby(["geo_value", "lag"], observed=True, sort=True):
        profiles, curves = [], []
        valid_rows = []
        reference_dates = frame.reference_date.to_numpy()
        row_index = frame.index.to_numpy()
        geo_text, lag_int = str(geo), int(lag)
        for position in range(len(row_index)):
            summary = cache.get((geo_text, pd.Timestamp(reference_dates[position]),
                                 target_lag, value_column))
            if summary is None or lag_int not in summary.profiles:
                continue
            profiles.append(summary.profiles[lag_int])
            curves.append(summary.trajectories[lag_int])
            valid_rows.append(row_index[position])
        if not valid_rows:
            continue
        tasks.append((str(geo), int(lag)))
        rowsets.append(np.asarray(valid_rows, int))
        raw_profiles.append(np.median(np.vstack(profiles), axis=0))
        trajectories.append(np.median(np.vstack(curves), axis=0))
        stages.append(float(np.median(stage_gap[np.asarray(valid_rows, int)])))
    if not tasks:
        return None
    return {"tasks": tasks, "rows": rowsets, "raw_profiles": raw_profiles, "trajectories": trajectories,
            "stages": stages, "case_revisions": (cases[target_column] - cases[value_column]).to_numpy(float),
            "case_days": pd.to_datetime(cases.reference_date).to_numpy().astype("datetime64[D]").astype(np.int32)}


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
