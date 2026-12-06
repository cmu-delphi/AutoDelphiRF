"""Task geometry for location and reporting-lag pooling."""
from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd


def _robust_scale(x):
    """Median centre and a scale for the process feature across tasks.

    The scale is the MAD; when the MAD is zero, the IQR; when that is zero
    too but the feature still varies, its range. A feature with no range is
    constant across tasks and the scale is None: it carries no distance and is
    left out, rather than entering the distance in its raw units.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return 0., None
    centre = float(np.median(x))
    mad = float(np.median(np.abs(x - centre)))
    if mad > 0:
        return centre, mad
    q1, q3 = np.quantile(x, [.25, .75])
    if q3 - q1 > 0:
        return centre, float(q3 - q1)
    spread = float(x.max() - x.min())
    return centre, (spread if spread > 0 else None)


def _positive_median(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.median(x)) if len(x) else 1.


def _exact_median(values: np.ndarray) -> float:
    """``float(np.median(values))`` for a 1-D array, without its dispatch cost.

    ``np.median`` spends ~0.44 s per 20k calls regardless of array length --
    essentially all overhead (asanyarray, axis/keepdims handling, the
    ``_median_nancheck`` path) -- and the profile calculation calls it twice
    per episode-lag suffix. A direct sort
    with exact middle indexing measured 7-14x faster at lengths 5-60 and
    agrees to 0.0e+00 on finite input.

    NaN is NOT equivalent: ``np.sort`` orders NaN last, so the middle elements
    shift and ``np.median([1, nan, 3])`` would return 3.0 instead of nan. Any
    NaN therefore falls back to ``np.median`` so propagation is unchanged.
    ``+-inf`` needs no guard: it sorts into place and both paths agree.
    """
    n = values.size
    if n == 0 or np.isnan(values).any():
        return float(np.median(values))
    ordered = np.sort(values)
    half = n >> 1
    if n & 1:
        return float(ordered[half])
    return float(ordered[half - 1] + ordered[half]) / 2.


def _profile_statistics(delta):
    """The process profile of one task-lag suffix: the MAD of its revision increments.

    ``median(|delta - median(delta)|)`` over the day-to-day increments of the
    episode's working-scale value on the daily grid (carried-forward days
    included, as for the curve): how erratic the revision steps are around their
    typical step. ``_summarize_episode`` passes suffix slices of one
    episode-wide ``diff``; ``diff(x[k:])`` is exactly ``diff(x)[k:]``.

    The process profile used to have four more coordinates -- the median gap
    between grid rows, the share of zero increments, the median increment and the
    median absolute increment. They were removed after a component analysis on
    seven datasets: the gap is always one day on the daily grid; the two
    increment medians describe the typical step, which the revision curve already
    carries; the zero-increment share mostly counts grid days without a raw record
    on weekly-release sources (NHSN, NSSP) and is almost entirely a proxy for
    reporting volume on CHNG. Keeping the MAD alone gave the same WIS as all five
    coordinates on CHNG fraction, the one dataset where dropping the profile
    entirely cost accuracy.
    """
    if not len(delta):
        raise ValueError("a completed task realization needs the task-lag release and target-lag release")
    med = _exact_median(delta)
    return np.array([_exact_median(np.abs(delta - med))], float)

def _suffix_medians(values: np.ndarray, starts: np.ndarray, pad) -> np.ndarray:
    """``_exact_median(values[k:])`` for every k in ``starts`` (each suffix non-empty), at once.

    Every suffix is one row of a matrix padded with ``pad`` (sorted after every value), the rows
    are sorted together, and each median is taken from the row's own length exactly as
    ``_exact_median`` takes it: the middle element, or the two middle elements added and then
    halved. Callers fall back to ``_exact_median`` when a NaN is present.
    """
    n = values.size
    index = starts[:, None] + np.arange(n)[None, :]
    inside = index < n
    matrix = np.where(inside, values[np.minimum(index, n - 1)], pad)
    matrix.sort(axis=1)
    lengths = n - starts
    half = lengths >> 1
    rows = np.arange(len(starts))
    upper = matrix[rows, half]
    lower = matrix[rows, np.maximum(half - 1, 0)]
    odd = (lengths & 1).astype(bool)
    out = np.empty(len(starts), float)
    out[odd] = upper[odd].astype(float)
    even = ~odd
    out[even] = (lower[even] + upper[even]).astype(float) / 2.
    return out


def _suffix_profile_statistics(delta, starts):
    """``_profile_statistics(delta[k:])`` for every k in ``starts`` at once, one row each;
    identical to the one-suffix computation (finite input; the caller falls back to the
    one-suffix path when a NaN is present)."""
    starts = np.asarray(starts, np.intp)
    n = delta.size
    med = _suffix_medians(delta, starts, np.inf)
    # |delta - med| per suffix: each row centred on its own median, padding kept last
    index = starts[:, None] + np.arange(n)[None, :]
    inside = index < n
    centred = np.where(inside, np.abs(delta[np.minimum(index, n - 1)] - med[:, None]), np.inf)
    centred.sort(axis=1)
    lengths = n - starts
    half = lengths >> 1
    rows = np.arange(len(starts))
    upper = centred[rows, half]; lower = centred[rows, np.maximum(half - 1, 0)]
    odd = (lengths & 1).astype(bool)
    mad = np.where(odd, upper, (lower + upper) / 2.)
    return mad[:, None]


@dataclass(frozen=True)
class EpisodeSummary:
    """Reusable quantities of one episode, keyed by start lag.

    An episode is the path of one location and reference date on the prepared
    triangle's daily grid, from its first row up to the target lag. It includes
    the carried-forward days: grid days without a raw record, which repeat the
    last record's value. On the working scale (a 7-day average) such a day's
    increment is 0 unless another reference date in its 7-day window received a
    record that day.

    ``profiles`` and ``trajectories`` hold, for every lag of the episode below the
    target lag, the process profile (MAD of the day-to-day increments from that
    lag on) and the curve (the spline's daily increments from that lag to the
    target lag). ``build_task_geometry`` reads a task's entries only for the
    reference dates where the task's lag is a genuine row.
    """
    profiles: dict[int, np.ndarray]
    trajectories: dict[int, np.ndarray]


def _summarize_episode(request):
    """Fit one spline through the target lag and derive every task-lag suffix."""
    key, lags, values, target_value, target_lag = request
    from scipy.interpolate import CubicSpline
    # Built with numpy rather than a per-episode DataFrame. Each step is the
    # exact equivalent of what the pandas version did:
    #   frame[isfinite(lag) & isfinite(value)]      -> boolean mask
    #   sort_values("lag", kind="mergesort")        -> argsort(kind="stable")
    #   drop_duplicates("lag", keep="last")         -> last index of each equal-lag run
    #   frame.loc[len(frame)] = [...] then re-sort  -> concatenate then stable re-sort
    # The pandas path cost a DataFrame construction, two sorts, a dedupe and a
    # row append per episode (the append alone was ~10 s on a chng fold).
    lag_array = np.asarray(lags, float)
    value_array = np.asarray(values, float)
    keep = np.isfinite(lag_array) & np.isfinite(value_array)
    lag_array, value_array = lag_array[keep], value_array[keep]
    order = np.argsort(lag_array, kind="stable")
    lag_array, value_array = lag_array[order], value_array[order]
    if len(lag_array):
        # keep="last" after a stable sort: retain the final row of each run of
        # equal lags, which is the latest in the original order.
        last_of_run = np.empty(len(lag_array), bool)
        last_of_run[-1] = True
        if len(lag_array) > 1:
            last_of_run[:-1] = lag_array[1:] != lag_array[:-1]
        lag_array = lag_array[last_of_run]
        value_array = value_array[last_of_run]
    endpoint_lag = int(target_lag)
    observed_lags = lag_array.astype(int)
    if len(lag_array) and endpoint_lag not in set(observed_lags.tolist()) and np.isfinite(target_value):
        # The target endpoint is the lag-L release carried by the target column.
        lag_array = np.concatenate([lag_array, [float(endpoint_lag)]])
        value_array = np.concatenate([value_array, [float(target_value)]])
        order = np.argsort(lag_array, kind="stable")
        lag_array, value_array = lag_array[order], value_array[order]
    if len(lag_array) < 2 or endpoint_lag not in set(lag_array.astype(int).tolist()):
        return key, None
    lags = lag_array
    values = value_array
    # Evaluate once through the complete prescribed target lag. Tasks still use only
    # genuinely observed start lags; values before the first release are never
    # routed, but retaining the full 0..L grid makes every cached episode share
    # the same indexing convention.
    grid = np.arange(0, int(target_lag) + 1, dtype=float)
    # NOTE: a dense-grid fast path (returning ``values`` directly when every
    # evaluation lag is already an observed knot) was implemented and REVERTED.
    # It is mathematically exact -- a spline interpolates at its own knots --
    # but scipy's evaluation there carries ~1.8e-15 of its own error, and
    # ``_positive_median``'s ``> 0`` filter turns that into a 5.9e-4 relative
    # shift in the curve scale: pairs whose curve distance was EXACTLY zero
    # (identical trajectories) become ~1e-16 and start entering the median.
    # That moved T_NN (1.757553126 -> 1.757471431), the queried-pair set and
    # the final pooling. Worth only 5% of prototype runtime, so the reference
    # spline call is kept.
    fitted = (np.interp(grid, lags, values) if len(lags) == 2 else
              CubicSpline(lags, values, bc_type="natural")(grid))
    increments = np.diff(fitted)
    # One diff per episode; every suffix is a slice of it.
    episode_delta = np.diff(values)
    profiles, trajectories = {}, {}
    positions = [position for position, lag_value in enumerate(lags)
                 if int(lag_value) < int(target_lag) and len(values) - position >= 2]
    # All suffix profiles of the episode in one vectorized pass (identical values); a NaN in the
    # increments keeps the one-suffix path, whose median propagates NaN.
    batched = None
    if positions and not np.isnan(episode_delta).any():
        batched = _suffix_profile_statistics(episode_delta, positions)
    for row, position in enumerate(positions):
        lag = int(lags[position])
        if batched is not None:
            profiles[lag] = batched[row].copy()
        else:
            profiles[lag] = _profile_statistics(episode_delta[position:])
        offset = lag - int(grid[0])
        trajectories[lag] = increments[offset:int(target_lag) - int(grid[0])].copy()
    return key, EpisodeSummary(profiles, trajectories)


class EpisodeSummaryCache:
    """Replay-scoped, leakage-safe cache of immutable completed-revision summaries.

    ``n_jobs=1`` is deliberately the default. Values above one use threads to
    prepare previously unseen episodes; SciPy's spline evaluation releases the
    GIL, while a thread pool avoids copying large episode arrays to processes.
    """
    def __init__(self, rolling: bool = False):
        self._summaries = {}
        self._inputs = {}
        self.rolling = bool(rolling)
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _fingerprint(request):
        """Everything ``_summarize_episode`` reads besides the key, as bytes."""
        _, lags, values, target_value, target_lag = request
        return (np.asarray(lags, float).tobytes(), np.asarray(values, float).tobytes(),
                np.float64(target_value).tobytes(), int(target_lag))

    def populate(self, requests, n_jobs=1):
        """Summaries for ``requests``. A cached summary is reused only when the episode's inputs are
        byte-identical to those it was computed from (``_summarize_episode`` depends on nothing else),
        so reuse never changes a value. With ``rolling``, only the episodes of the latest call are kept:
        consecutive origins of a backtest share most of their training window."""
        missing = []
        prints = {}
        for request in requests:
            fp = self._fingerprint(request)
            prints[request[0]] = fp
            if request[0] in self._summaries and self._inputs.get(request[0]) == fp:
                self.hits += 1
            else:
                self.misses += 1
                missing.append(request)
        if self.rolling:
            self._summaries = {k: v for k, v in self._summaries.items() if k in prints}
            self._inputs = {k: v for k, v in self._inputs.items() if k in prints}
        if int(n_jobs) < 1:
            raise ValueError("geometry_n_jobs must be at least 1")
        if int(n_jobs) == 1 or len(missing) < 2:
            completed = map(_summarize_episode, missing)
        else:
            with ThreadPoolExecutor(max_workers=int(n_jobs)) as executor:
                completed = list(executor.map(_summarize_episode, missing))
        for key, summary in completed:
            self._summaries[key] = summary
            self._inputs[key] = prints[key]

    def get(self, key):
        return self._summaries.get(key)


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
