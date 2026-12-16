"""Task geometry for location and reporting-lag pooling."""
from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from ...core.defaults import parse_genuine_event

# Shared with the compact backend (``shared.geometry``); re-exported here for the reference API.
from .shared.geometry import (EpisodeSummary, EpisodeSummaryCache, _exact_median,  # noqa: F401
                            _positive_median, _profile_statistics, _robust_scale, _suffix_medians,
                            _suffix_profile_statistics, _summarize_episode)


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
    # Episodes: every daily-grid row with a value up to the target lag, carried-forward
    # days included, so every episode shares the same daily indexing. The cases above
    # (task rows, stage term) are genuine rows only.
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
    # |target - baseline| per case once; ``cases`` has a fresh RangeIndex, so a task's rows
    # (index labels) are positions into this array -- the values of
    # ``abs(cases.loc[rows, target] - cases.loc[rows, baseline])``.
    stage_gap = np.abs(cases[target_column].to_numpy() - cases[baseline_column].to_numpy())
    for (geo, lag), frame in cases.groupby(["geo_value", "lag"], observed=True, sort=True):
        profiles, curves = [], []
        valid_rows = []
        # Reference dates and index values as arrays (not per-row Series); the
        # index VALUES feed ``cases.loc[valid_rows]`` below.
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
    raw_profiles = np.vstack(raw_profiles)
    scaled = [_robust_scale(raw_profiles[:, j]) for j in range(raw_profiles.shape[1])]
    kept = [j for j, (_, scale) in enumerate(scaled) if scale is not None]
    if kept:
        profiles = np.column_stack([(raw_profiles[:, j] - scaled[j][0]) / scaled[j][1]
                                    for j in kept])
    else:
        # Every process feature is constant across tasks: no process distance.
        profiles = np.zeros((len(raw_profiles), 1))
    n = len(tasks)
    # RevRoute's scales, threshold and pools are all defined on a sparse queried
    # subset of task pairs, so only the prototypes are returned here.
    return TaskGeometry(tasks, rowsets, profiles, trajectories,
                        np.asarray(stages), {}, np.empty((0, 0)), None,
                        np.array([]), [], 0, np.zeros(n, int),
                        case_revisions=(cases[target_column] - cases[value_column]).to_numpy(float),
                        case_key=(id(training), len(training), target_lag, target_column, value_column,
                                  bool(train_genuine_events_only)))


__all__ = ["EpisodeSummaryCache", "TaskGeometry", "build_task_geometry"]
