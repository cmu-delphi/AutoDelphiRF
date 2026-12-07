"""Adaptive pooling for location and reporting-lag combinations."""
from __future__ import annotations

from .. import clustering as _ref
from .settings import stage1_linkage   # definitions identical to the reference module are taken from it
from dataclasses import dataclass
import heapq
import itertools

import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform

from .geometry import _positive_median, build_task_geometry

# Fixed structural tolerance: a direction closes after this many CONSECUTIVE
# unsupported observed release steps. "The value two is a fixed structural
# tolerance, not a tuned lag window."
CLOSE_AFTER_UNSUPPORTED = _ref.CLOSE_AFTER_UNSUPPORTED


adjacent_observed_lags = _ref.adjacent_observed_lags


SparseTaskGeometry = _ref.SparseTaskGeometry


structural_candidates = _ref.structural_candidates


class LagNeighbours:
    """``N_0`` of every task without listing it: the other tasks of its lag group, then the previous
    and the following observed lag of the same location -- ``structural_candidates`` in its order.

    Listing every same-lag task for every task takes (tasks x locations) entries, quadratic in the
    number of locations. Consumers that use the group structure (credibility counts, task references,
    candidate pools) read ``group``, ``members`` and ``adjacent``; ``nbrs[u]`` still returns the
    explicit array, built on demand, for every other use.
    """

    def __init__(self, group: np.ndarray, members: list[np.ndarray], adjacent: list[np.ndarray]):
        self.group = np.asarray(group, np.int64)    # lag-group code of each task
        self.members = members                       # tasks of each group, in by_lag order
        self.adjacent = adjacent                     # 0-2 same-location tasks at adjacent observed lags

    @classmethod
    def from_geometry(cls, geometry: SparseTaskGeometry) -> "LagNeighbours":
        lags = sorted(geometry.by_lag)
        code = {lag: k for k, lag in enumerate(lags)}
        group = np.array([code[int(lag)] for lag in geometry.lags], np.int64)
        members = [np.asarray(geometry.by_lag[lag], np.int64) for lag in lags]
        adjacent = []
        for geo, lag in geometry.tasks:
            previous, following = geometry.adjacent.get(int(lag), (None, None))
            out = []
            for neighbour in (previous, following):
                if neighbour is None:
                    continue
                candidate = geometry.by_location.get(geo, {}).get(int(neighbour))
                if candidate is not None:
                    out.append(int(candidate))
            adjacent.append(np.asarray(out, np.int64))
        return cls(group, members, adjacent)

    def __len__(self) -> int:
        return len(self.group)

    def __getitem__(self, u: int) -> np.ndarray:
        same = self.members[self.group[u]]
        return np.concatenate([same[same != u], self.adjacent[u]])


calibrate_sparse_scales = _ref.calibrate_sparse_scales


nearest_neighbor_threshold = _ref.nearest_neighbor_threshold


same_location_search = _ref.same_location_search


cross_location_valley_search = _ref.cross_location_valley_search


def coherence_preserving_pools(geometry: SparseTaskGeometry, threshold: float,
                               method: str = "auto", pairs: np.ndarray | None = None,
                               values: np.ndarray | None = None) -> np.ndarray:
    """Thresholded COMPLETE-linkage agglomeration on the queried geometry.

    The spec prescribes GREEDY agglomeration: "Repeatedly merge the pair (A,B)
    having the smallest finite D_CL^Q(A,B) whenever D_CL^Q(A,B) <= T_NN. Stop
    when no admissible merge remains. Ties are broken deterministically by the
    lexicographic order of the sorted task identifiers." That is implemented
    directly here.

    It is NOT interchangeable with building a complete-linkage tree and
    cutting it at T_NN. Merge heights are monotone, so the cut does select a
    prefix of the same merge sequence -- but complete linkage is not
    tie-order independent, and on this geometry ties are common (identical
    prototypes give many distances of exactly zero). Merging a different tied
    pair reshapes every later pool diameter, so another tie order (e.g.
    scipy's) reaches a different partition, which also depends on the
    sentinel used for unqueried pairs. Both honour max D_task <= T_NN, so the
    diameter guarantee does NOT certify equivalence.

    The tie rule is therefore load-bearing. ``np.argmin`` over the flattened
    matrix takes the lowest (a,b) index pair, and ``geometry.tasks`` is sorted
    by task identifier, so index order is the spec's lexicographic order.

    Speed comes from working on the admissible pairs only, without changing the merge rule.
    ``+inf`` marks unqueried or unsupported pairs, and the Lance-Williams update for
    complete linkage, D_CL(A u B, C) = max(D_CL(A,C), D_CL(B,C)), propagates it: after
    merging A and B, C stays admissible only if it was admissible to both. So each pool
    keeps a map of its admissible neighbours (all values are at most ``T_NN``), a merge
    only visits the neighbours of the two pools, and a heap keyed by
    ``(D_CL, smaller pool id, larger pool id)`` yields the next merge. A pool's id is the
    smaller id of the two pools it came from (its first task's index, as tasks are sorted
    by identifier), so the heap order is the spec's tie rule: the lowest (a, b) index pair
    among the smallest distances, which ``np.argmin`` over the full pool-pair matrix
    selected. Entries made stale by a merge are skipped when popped. Time and memory grow
    with the number of admissible pairs instead of the square of the number of tasks
    (a 23,495-task origin needed a 4.4 GB matrix).

    ``method``: ``"sparse"`` as above; ``"dense"`` runs the same merges on the full pool-pair
    matrix with row minima (faster while the matrix is small); ``"auto"`` (default) uses dense
    up to ``DENSE_LINKAGE_MAX_TASKS`` tasks and sparse above. Both give identical pools.

    ``pairs`` (rows i, j) and ``values``: the queried pairs and their distances, as
    ``search_admissible_pairs`` returns them; by default they are read from the geometry's
    cache of queried pairs. Pairs above ``T_NN`` or not finite are ignored either way.
    """
    if method == "auto":
        method = "dense" if len(geometry.tasks) <= DENSE_LINKAGE_MAX_TASKS else "sparse"
        if pairs is None:
            pairs, values = _queried_pairs(geometry)
        admissible = np.isfinite(values) & (values <= threshold) & (pairs[:, 0] != pairs[:, 1])
        if len(geometry.tasks) > 1 and admissible.any() and \
                np.all(values[admissible] == values[admissible][0]):
            return _equal_value_complete_linkage(geometry, pairs[admissible])
    if method == "dense":
        return _dense_complete_linkage(geometry, threshold, pairs, values)
    if method != "sparse":
        raise ValueError(f"method must be 'auto', 'dense' or 'sparse', got {method!r}")
    return _sparse_complete_linkage(geometry, threshold, pairs, values)


_queried_pairs = _ref._queried_pairs


#: Up to this many tasks the stage-1 complete linkage uses the dense pool-pair matrix (200 MB at
#: 5,000 tasks); above it, the sparse heap. Both give identical pools: dense was faster at 3,552
#: tasks (3.7 s vs 4.4 s), sparse at 7,104 (21 s vs 26 s) and 23,495 (515 s vs 1,546 s).
DENSE_LINKAGE_MAX_TASKS = _ref.DENSE_LINKAGE_MAX_TASKS


#: Largest adjacency bit matrix (bytes) for the compiled equal-value linkage; larger problems use arrays.
BITSET_LINKAGE_MAX_BYTES = _ref.BITSET_LINKAGE_MAX_BYTES


_equal_value_complete_linkage = _ref._equal_value_complete_linkage


_dense_complete_linkage = _ref._dense_complete_linkage


#: The merge sequence (kept pool, merged pool, D_CL) of the latest compiled linkage, for verification.
LAST_LINKAGE_MERGES = None


def _compiled_complete_linkage_roots(n: int, pairs: np.ndarray, values: np.ndarray):
    """Each task's final pool root from ``_merge_kernels.complete_linkage_parents``, or None when a pair
    occurs twice (the dict version keeps the last value for the row and both in the heap).

    Memory is about 40 bytes per admissible pair (rows in both directions as int32 neighbour + float64
    value, and the heap as float64 + two int64), against ~200 for the dict-of-dicts version."""
    from . import _merge_kernels
    lo = np.minimum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    hi = np.maximum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    val = np.ascontiguousarray(values, dtype=np.float64)
    indptr, nbr, ev = _merge_kernels.adjacency_rows(n, lo, hi, val)
    if indptr[0] < 0:
        return None
    order = np.lexsort((hi, lo, val))   # sorted (value, a, b): a valid heap, heapify's pop order
    hv, ha, hb = val[order], lo[order], hi[order]
    del order, lo, hi, val
    ta = np.empty(max(n, 1), np.int64); tb = np.empty(max(n, 1), np.int64); tv = np.empty(max(n, 1))
    parent, merges = _merge_kernels.complete_linkage_parents(n, indptr, nbr, ev, hv, ha, hb, ta, tb, tv)
    global LAST_LINKAGE_MERGES
    LAST_LINKAGE_MERGES = (ta[:merges].copy(), tb[:merges].copy(), tv[:merges].copy())
    root = parent.copy()
    while True:
        nxt = root[root]
        if np.array_equal(nxt, root):
            return root
        root = nxt


def _sparse_complete_linkage(geometry: SparseTaskGeometry, threshold: float,
                            pairs: np.ndarray | None = None, values: np.ndarray | None = None) -> np.ndarray:
    """Greedy complete linkage on the admissible pairs only (see coherence_preserving_pools)."""
    n = len(geometry.tasks)
    if n <= 1:
        return np.zeros(max(n, 0), int)
    if pairs is None:
        pairs, values = _queried_pairs(geometry)
    if not len(pairs):
        return np.arange(n)
    admissible = np.isfinite(values) & (values <= threshold) & (pairs[:, 0] != pairs[:, 1])
    from . import _merge_kernels
    if _merge_kernels.AVAILABLE:     # the compiled linkage; the dict version below without numba
        roots = _compiled_complete_linkage_roots(n, pairs[admissible], values[admissible])
        if roots is not None:
            return _labels_from_roots(geometry, roots)
    neighbours: dict[int, dict[int, float]] = {}
    heap = []
    for (i, j), value in zip(pairs[admissible].tolist(), values[admissible].tolist()):
        if i > j:
            i, j = j, i
        neighbours.setdefault(i, {})[j] = value
        neighbours.setdefault(j, {})[i] = value
        heap.append((value, i, j))
    heapq.heapify(heap)
    members = {i: [i] for i in range(n)}
    while heap:
        value, a, b = heapq.heappop(heap)
        # Stale: a pool merged away, or the pair's linkage has changed since it was pushed.
        if a not in members or b not in members or neighbours.get(a, {}).get(b) != value:
            continue
        # a < b, so the merged pool keeps id a, as the matrix version kept row a.
        row_a = neighbours.pop(a)
        row_b = neighbours.pop(b)
        merged = {}
        for c, value_a in row_a.items():
            if c == b:
                continue
            row_c = neighbours[c]
            value_b = row_b.get(c)
            if value_b is None:
                del row_c[a]          # admissible to a only: max is +inf
                continue
            linkage = max(value_a, value_b)
            merged[c] = linkage
            row_c[a] = linkage
            if linkage != value_a:
                heapq.heappush(heap, (linkage, min(a, c), max(a, c)))
        for c in row_b:
            if c != a:
                neighbours[c].pop(b, None)
        neighbours[a] = merged
        members[a] = members[a] + members.pop(b)
    labels = np.zeros(n, int)
    for new_label, key in enumerate(sorted(members, key=lambda k: sorted(
            geometry.tasks[i] for i in members[k]))):
        for member in members[key]:
            labels[member] = new_label
    return labels


enforce_minimum_pool_rows = _ref.enforce_minimum_pool_rows


_LocationStages = _ref._LocationStages


_lag_rows = _ref._lag_rows




def _pair_arrays(geometry: SparseTaskGeometry):
    """Profiles, NaN-padded trajectories with their lengths and leading finite counts, and stages, as
    contiguous arrays for ``_merge_kernels.pair_distances`` (built once per geometry)."""
    arrays = getattr(geometry, "_pair_arrays_cache", None)
    if arrays is None:
        n = len(geometry.tasks)
        tlen = np.array([len(t) for t in geometry.trajectories], np.int64)
        traj = np.full((n, int(tlen.max()) if n else 0), np.nan)
        tfin = np.zeros(n, np.int64)
        for i, t in enumerate(geometry.trajectories):
            traj[i, :len(t)] = t
            bad = np.flatnonzero(~np.isfinite(t))
            tfin[i] = bad[0] if len(bad) else len(t)
        prof = np.ascontiguousarray(geometry.profiles.reshape(n, -1), dtype=np.float64)
        arrays = (prof, traj, tlen, tfin, np.ascontiguousarray(geometry.stages, dtype=np.float64))
        geometry._pair_arrays_cache = arrays
    return arrays


class _LagDistances:
    """``D_task`` from tasks of one lag (by row within the lag) to any tasks, evaluated on request.

    ``get(rows, tasks, limit)`` returns the distances, or +inf where the lower bound proves the value
    exceeds both ``threshold`` and ``limit`` (see ``_merge_kernels.pair_distances``); ``limit`` +inf asks
    for exact values. Falls back to the full ``_lag_rows`` matrix (exact values) when the compiled
    kernel is unavailable or does not reproduce it on this geometry.
    """

    def __init__(self, geometry: SparseTaskGeometry, lag: int, scales: tuple, threshold: float):
        from . import _merge_kernels
        self.rows_task = geometry.by_lag[lag]
        self.threshold = float(threshold)
        self.scales = tuple(float(x) for x in scales)
        self.matrix = None
        self.arrays = None
        # Only the distances the walks request, compiled (with lower-bound pruning), after a per-geometry
        # check that they reproduce ``_lag_rows``; else the full rows.
        if _merge_kernels.AVAILABLE and _pair_distances_verified(geometry, scales):
            self.arrays = _pair_arrays(geometry)
        else:
            self.matrix = _lag_rows(geometry, lag, scales)

    def get(self, rows, tasks, limit=None):
        rows = np.asarray(rows, np.int64); tasks = np.asarray(tasks, np.int64)
        if self.matrix is not None:
            return self.matrix[rows, tasks]
        from . import _merge_kernels
        if limit is None:
            limit = np.full(len(rows), np.inf)
        prof, traj, tlen, tfin, stages = self.arrays
        sp, sc, ss = self.scales
        return _merge_kernels.pair_distances(self.rows_task[rows].astype(np.int64), tasks, prof, traj, tlen, tfin,
                                             stages, sp, sc, ss, self.threshold,
                                             np.asarray(limit, np.float64))


def _pair_distances_verified(geometry: SparseTaskGeometry, scales: tuple) -> bool:
    """The compiled distances equal the raw-block distances bit for bit on a sample of this geometry
    (up to 40 tasks of each of 6 lags against up to 40 tasks of every lag; cdist computes every pair on
    its own, so a block of a subset holds the full block's values). Checked once per geometry and scales."""
    key = tuple(float(x) for x in scales)
    cache = getattr(geometry, "_pair_check", {})
    if key not in cache:
        from . import _merge_kernels
        prof, traj, tlen, tfin, stages = _pair_arrays(geometry)
        lags = sorted(geometry.by_lag)
        ok = True
        for lag in lags[:: max(1, len(lags) // 6)][:6]:
            for other in lags:
                small, large = min(lag, other), max(lag, other)
                a_index, b_index = geometry.by_lag[small][:40], geometry.by_lag[large][:40]
                proc = cdist(geometry.profiles[a_index], geometry.profiles[b_index], metric="euclidean")
                left = np.vstack([geometry.trajectories[i] for i in a_index])
                right = np.vstack([geometry.trajectories[i] for i in b_index])
                common = min(left.shape[1], right.shape[1])
                curve = (cdist(left[:, :common], right[:, :common], metric="euclidean") / np.sqrt(common)
                         if common else np.zeros((len(a_index), len(b_index))))
                stage = np.abs(geometry.stages[a_index][:, None] - geometry.stages[b_index][None, :])
                want = geometry._scaled_distances(np.stack([proc, curve, stage]), key)
                rr = np.repeat(a_index, len(b_index)).astype(np.int64)
                cc = np.tile(b_index, len(a_index)).astype(np.int64)
                got = _merge_kernels.pair_distances(rr, cc, prof, traj, tlen, tfin, stages, *key, np.inf,
                                                    np.full(len(rr), np.inf))
                ok &= bool(np.array_equal(got, want.ravel(), equal_nan=True))
        cache[key] = ok
        geometry._pair_check = cache
    return cache[key]


def _raw_component(geometry: SparseTaskGeometry, key: tuple, column: int) -> np.ndarray:
    """One raw component of ``geometry._compute_raw_block(key)`` (0 proc, 1 curve, 2 stage), with the
    same operations, without computing the other two."""
    a_index, b_index = geometry.by_lag[key[0]], geometry.by_lag[key[1]]
    if column == 0:
        return cdist(geometry.profiles[a_index], geometry.profiles[b_index], metric="euclidean")
    if column == 1:
        left = np.vstack([geometry.trajectories[i] for i in a_index])
        right = np.vstack([geometry.trajectories[i] for i in b_index])
        common_length = min(left.shape[1], right.shape[1])
        return (cdist(left[:, :common_length], right[:, :common_length], metric="euclidean")
                / np.sqrt(common_length)) if common_length else np.zeros((len(a_index), len(b_index)))
    return np.abs(geometry.stages[a_index][:, None] - geometry.stages[b_index][None, :])


def _calibrate_and_threshold(geometry: SparseTaskGeometry):
    """``calibrate_sparse_scales`` and ``T_NN`` computed per lag block, with the ``E_0`` pairs.

    Same scales (positive medians of the same raw component values over ``E_0``), same ``m_u`` in
    the same task order, so the same ``T_NN``. Returns (scales, nearest, members, threshold,
    E_0 pairs within ``T_NN`` as (i, j) arrays with their distances, in E_0 order).
    """
    lags = sorted(geometry.by_lag)

    def adjacent_pairs(lag):
        """The E_0 pairs of ``lag`` and its following observed lag in the same location, as
        (row in lag block, column in following block, task, task), in location order."""
        following = geometry.adjacent[lag][1]
        if following is None:
            return None, None
        pairs = [(geometry.within_lag[stage_map[lag]], geometry.within_lag[stage_map[following]],
                  stage_map[lag], stage_map[following])
                 for stage_map in geometry.by_location.values()
                 if lag in stage_map and following in stage_map]
        return following, (tuple(map(np.asarray, zip(*pairs))) if pairs else None)

    n_edges = sum(len(geometry.by_lag[lag]) * (len(geometry.by_lag[lag]) - 1) // 2 for lag in lags)
    for lag in lags:
        _, adjacent = adjacent_pairs(lag)
        n_edges += len(adjacent[0]) if adjacent is not None else 0
    if not n_edges:
        empty = np.zeros(0, np.int64)
        return {"proc": 1., "curve": 1., "stage": 1.}, np.array([]), [], 0., (empty, empty, np.zeros(0))
    # Scales: the positive median of each raw component over E_0 (``_positive_median``), one component at
    # a time. Only the positive finite values are kept, in one buffer, and the median partitions it in
    # place: the same order statistics, so the same value, without holding all three components (and
    # their stacked copy) of every E_0 pair at once.
    scales = {}
    buffer = np.empty(n_edges)
    for column, name in enumerate(("proc", "curve", "stage")):
        k = 0
        for lag in lags:
            index = geometry.by_lag[lag]
            p, q = np.triu_indices(len(index), 1)
            parts = [_raw_component(geometry, (lag, lag), column)[p, q]]
            following, adjacent = adjacent_pairs(lag)
            if adjacent is not None:
                pa, pb, _, _ = adjacent
                parts.append(_raw_component(geometry, (lag, following), column)[pa, pb])
            for values in parts:
                values = values[np.isfinite(values) & (values > 0)]
                buffer[k:k + len(values)] = values
                k += len(values)
        scales[name] = float(np.median(buffer[:k], overwrite_input=True)) if k else 1.
    del buffer
    geometry.scales = scales
    scale_tuple = (scales["proc"], scales["curve"], scales["stage"])
    # Distances of the E_0 pairs and m_u = min over N_0(u), per task in position order.
    # m_u is Python's min() over N_0(u) in structural_candidates order (same-lag tasks, then
    # the previous and the following lag of the same location): NaN when the FIRST of them is
    # NaN (nothing compares below NaN), otherwise the smallest non-NaN value. So the minimum
    # here ignores NaN (fmin), and the first candidate's value is kept to restore that case.
    n = len(geometry.tasks)
    nearest_by_task = np.full(n, np.inf)
    has_neighbour = np.zeros(n, bool)
    first_value = np.full(n, np.nan)
    first_known = np.zeros(n, bool)   # the first candidate is a same-lag task
    adjacent_seen = np.zeros(n, bool)  # an adjacent-lag candidate was met (lags ascending)
    for lag in lags:
        index = geometry.by_lag[lag]
        block = geometry._scaled_distances(geometry._compute_raw_block((lag, lag)), scale_tuple)
        if len(index) > 1:
            masked = block.copy()
            np.fill_diagonal(masked, np.nan)
            # fmin, not assignment: the previous lag's adjacent pairs already reached these tasks.
            nearest_by_task[index] = np.fmin(nearest_by_task[index], np.nanmin(
                np.where(np.isnan(masked), np.inf, masked), axis=1))
            has_neighbour[index] = True
            # First same-lag candidate: the lag's first task, or its second for that task itself.
            first_column = np.zeros(len(index), int); first_column[0] = 1
            first_value[index] = block[np.arange(len(index)), first_column]
            first_known[index] = True
        following = geometry.adjacent[lag][1]
        if following is not None:
            pairs = [(geometry.within_lag[stage_map[lag]], geometry.within_lag[stage_map[following]],
                      stage_map[lag], stage_map[following])
                     for stage_map in geometry.by_location.values()
                     if lag in stage_map and following in stage_map]
            if pairs:
                pa, pb, ta, tb = map(np.asarray, zip(*pairs))
                block = geometry._scaled_distances(geometry._compute_raw_block((lag, following)), scale_tuple)
                values = block[pa, pb]
                finite_or_inf = np.where(np.isnan(values), np.inf, values)
                nearest_by_task[ta] = np.fmin(nearest_by_task[ta], finite_or_inf)
                nearest_by_task[tb] = np.fmin(nearest_by_task[tb], finite_or_inf)
                has_neighbour[ta] = True; has_neighbour[tb] = True
                # Without same-lag candidates, ta's first is its following lag (it has no
                # previous one here only if none exists), tb's first is its previous lag.
                tb_first = ~first_known[tb] & np.isnan(first_value[tb]) & ~adjacent_seen[tb]
                first_value[tb[tb_first]] = values[tb_first]
                adjacent_seen[tb] = True
                ta_first = ~first_known[ta] & ~adjacent_seen[ta]
                first_value[ta[ta_first]] = values[ta_first]
                adjacent_seen[ta] = True
    # A task whose candidates are all NaN keeps +inf from the fmin; Python's min gives NaN then,
    # as it does whenever the first candidate is NaN.
    nearest_by_task[np.isnan(first_value) & has_neighbour] = np.nan
    members = np.flatnonzero(has_neighbour).tolist()
    nearest = nearest_by_task[has_neighbour]
    threshold = nearest_neighbor_threshold(nearest)
    # The E_0 pairs within T_NN with their distances, in E_0 order (each lag's pairs, then its
    # adjacent-lag pairs): all that the searches read from them.
    edge_i, edge_j, edge_d = [], [], []
    for lag in lags:
        index = geometry.by_lag[lag]
        block = geometry._scaled_distances(geometry._compute_raw_block((lag, lag)), scale_tuple)
        p, q = np.triu_indices(len(index), 1)
        values = block[p, q]
        keep = np.isfinite(values) & (values <= threshold)
        edge_i.append(index[p][keep]); edge_j.append(index[q][keep]); edge_d.append(values[keep])
        following, adjacent = adjacent_pairs(lag)
        if adjacent is not None:
            pa, pb, ta, tb = adjacent
            values = geometry._scaled_distances(geometry._compute_raw_block((lag, following)), scale_tuple)[pa, pb]
            keep = np.isfinite(values) & (values <= threshold)
            edge_i.append(ta[keep]); edge_j.append(tb[keep]); edge_d.append(values[keep])
    edges = (np.concatenate(edge_i).astype(np.int64), np.concatenate(edge_j).astype(np.int64),
             np.concatenate(edge_d))
    return scales, nearest, members, threshold, edges


class _VisitedRuns:
    """For ``stage1_best_candidate``: instead of the pairs, the run of stage positions each task's walks
    visited over each location (min and max position per row of the lag and location)."""

    def __init__(self, n_rows, stages):
        self.stages = stages
        self.lo = np.full((n_rows, len(stages.geos)), np.iinfo(np.int16).max, np.int16)
        self.hi = np.full((n_rows, len(stages.geos)), -1, np.int16)

    def record(self, rows, tasks):
        from .stage1_best_candidate import record_runs
        tasks = np.asarray(tasks, np.int64)
        record_runs(self.lo, self.hi, np.asarray(rows, np.int64), self.stages.task_geo[tasks],
                    self.stages.position[tasks].astype(np.int16))


def _visit(visited, rows, tasks, values, threshold):
    """Record the evaluated pairs within ``threshold`` (all a search returns), in evaluation order.
    With ``_VisitedRuns``, every evaluated position (its run, not the pair)."""
    if isinstance(visited, _VisitedRuns):
        visited.record(rows, tasks)
        return
    keep = np.isfinite(values) & (values <= threshold)
    visited.append((rows[keep], tasks[keep], values[keep]))


def _walk(rows, D, stages, start, step, threshold, valley, running=None, visited=None):
    """Walk stage positions ``start, start + step, ...`` of each pair's location, in lockstep.

    ``valley``: the cross-location rule (a miss is a value above ``T_NN`` that does not improve
    the running minimum; two consecutive misses close the direction). Otherwise the
    same-location rule (a miss is a value above ``T_NN``; two consecutive misses close it).
    Every evaluated pair is appended to ``visited`` as (row, task, value).
    """
    geo, cursor = rows["geo"], start.copy()
    active = np.ones(len(cursor), bool)
    previous = np.zeros(len(cursor), bool)
    misses = np.zeros(len(cursor), np.int64)
    if running is None:
        running = np.full(len(cursor), np.inf)
    while True:
        inside = active & (cursor >= 0) & (cursor < stages.count[geo])
        if not inside.any():
            break
        idx = np.flatnonzero(inside)
        task = stages.task[geo[idx], cursor[idx]]
        # Exact where it decides anything; +inf where the lower bound already proves a miss: above
        # T_NN, and (valley) not below the running minimum.
        value = D.get(rows["row"][idx], task, running[idx] if valley else np.full(len(idx), -np.inf))
        _visit(visited, rows["row"][idx], task, value, threshold)
        if valley:
            miss = (value > threshold) & ~(value < running[idx])
            running[idx] = np.where(value < running[idx], value, running[idx])
            stop = miss & previous[idx]
            previous[idx] = miss
        else:
            misses[idx] = np.where(value <= threshold, 0, misses[idx] + 1)
            stop = misses[idx] >= CLOSE_AFTER_UNSUPPORTED
        active[:] = False
        active[idx[~stop]] = True
        cursor = cursor + step


def _search_lag(geometry, lag, scale_tuple, stages, threshold, runs=False):
    """One lag of ``search_admissible_pairs``: its queried pairs within ``threshold`` as (i, j, D);
    with ``runs``, the walks' visited runs instead, (lo, hi) per task of the lag and location."""
    tasks = geometry.by_lag[lag]
    D = _LagDistances(geometry, lag, scale_tuple, threshold)
    visited = _VisitedRuns(len(tasks), stages) if runs else []
    own = stages.task_geo[tasks]
    # Same location: from the task's own stage, both directions.
    origin = np.array([geometry.stages_of[geometry.tasks[t][0]].index(lag) for t in tasks], np.int64)
    rows = {"row": np.arange(len(tasks)), "geo": own}
    for step in (1, -1):
        _walk(rows, D, stages, origin + step, step, threshold, valley=False, visited=visited)
    # Other locations: every (task, location) pair.
    n_geo = len(stages.geos)
    row = np.repeat(np.arange(len(tasks)), n_geo)
    geo = np.tile(np.arange(n_geo), len(tasks))
    other = geo != own[row]
    row, geo = row[other], geo[other]
    anchor = np.array([np.searchsorted(stages.lag[g, :stages.count[g]], lag) for g in range(n_geo)])[geo]
    centre_here = (anchor < stages.count[geo]) & (stages.lag[geo, np.minimum(anchor, stages.lag.shape[1] - 1)] == lag)
    # With a centre: visit it, then each direction whose first step improves on it.
    r, g, a = row[centre_here], geo[centre_here], anchor[centre_here]
    if len(r):
        centre_task = stages.task[g, a]
        centre_value = D.get(r, centre_task)
        _visit(visited, r, centre_task, centre_value, threshold)
        for step in (1, -1):
            first = a + step
            inside = (first >= 0) & (first < stages.count[g])
            idx = np.flatnonzero(inside)
            first_task = stages.task[g[idx], first[idx]]
            # Needed exactly only if admissible or below the centre (then the walk continues from it).
            first_value = D.get(r[idx], first_task, centre_value[idx])
            _visit(visited, r[idx], first_task, first_value, threshold)
            go = first_value < centre_value[idx]
            idx = idx[go]
            if len(idx):
                _walk({"row": r[idx], "geo": g[idx]}, D, stages, first[idx] + step, step, threshold,
                      valley=True, running=first_value[go].copy(), visited=visited)
    # Without a centre: from the nearest stage on each side, running minimum from +inf.
    r, g, a = row[~centre_here], geo[~centre_here], anchor[~centre_here]
    if len(r):
        for start, step in ((a - 1, -1), (a, 1)):
            _walk({"row": r, "geo": g}, D, stages, start, step, threshold, valley=True,
                  visited=visited)
    if runs:
        return visited.lo, visited.hi
    if visited:
        vr = np.concatenate([v[0] for v in visited]); vt = np.concatenate([v[1] for v in visited])
        vd = np.concatenate([v[2] for v in visited])
        ok = np.isfinite(vd) & (vd <= threshold)
        # int32 task indices: half the memory and transfer of the (many) admissible pairs.
        return tasks[vr[ok]].astype(np.int32), vt[ok].astype(np.int32), vd[ok]
    return None


_SEARCH_JOB = None  # (geometry, scale_tuple, stages, threshold, as_bits, runs) shared with forked workers
def _search_lag_job(lag):
    geometry, scale_tuple, stages, threshold, as_bits, runs = _SEARCH_JOB
    found = _search_lag(geometry, lag, scale_tuple, stages, threshold, runs=runs)
    if not as_bits:
        return found
    # One lag's admissible pairs as bit rows (its tasks x all tasks): ~2 MB instead of the pair arrays.
    from . import _merge_kernels
    tasks = geometry.by_lag[lag]
    words = (len(geometry.tasks) + 63) >> 6
    if found is None:
        return None
    local = np.searchsorted(tasks, found[0])  # tasks of a lag are sorted, found[0] are among them
    return _merge_kernels.rows_to_bits(len(tasks), words, local.astype(np.int64), found[1].astype(np.int64))


def _map_lags(geometry, scale_tuple, stages, threshold, workers, as_bits, runs=False):
    """Each lag's search result, in lag order (forked processes when ``workers`` > 1)."""
    global _SEARCH_JOB
    lags = sorted(geometry.by_lag)
    workers = min(int(workers or 1), len(lags))
    _SEARCH_JOB = (geometry, scale_tuple, stages, threshold, as_bits, runs)
    try:
        if workers > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(workers) as pool:
                return lags, pool.map(_search_lag_job, lags, chunksize=1)
        return lags, [_search_lag_job(lag) for lag in lags]
    finally:
        _SEARCH_JOB = None


bitset_stage1_available = _ref.bitset_stage1_available


def search_admissible_bits(geometry: SparseTaskGeometry, workers: int = 1, setup=None):
    """``search_admissible_pairs`` for ``T_NN = 0``, returning the admissible pairs as a symmetric
    adjacency bit matrix (diagonal clear) instead of pair arrays. With ``T_NN = 0`` every admissible
    distance is exactly 0, so the pairs are all complete linkage reads (its equal-value case); the
    same pairs as the arrays, without building, transferring or deduplicating ~10^7-10^8 of them.
    Returns ((scales, nearest, members, threshold, bits) or None when not applicable, setup); setup is
    the calibration, for ``search_admissible_pairs(setup=...)``."""
    from . import _merge_kernels
    setup = setup or _calibrate_and_threshold(geometry)
    scales, nearest, members, threshold, (ei, ej, ed) = setup
    n = len(geometry.tasks)
    if not len(nearest) or threshold != 0 or not bitset_stage1_available(n):
        return None, setup
    scale_tuple = (scales["proc"], scales["curve"], scales["stage"])
    stages = _LocationStages(geometry)
    words = (n + 63) >> 6
    keep = np.isfinite(ed) & (ed <= threshold)
    bits = _merge_kernels.rows_to_bits(n, words, np.asarray(ei[keep], np.int64), np.asarray(ej[keep], np.int64))
    lags, blocks = _map_lags(geometry, scale_tuple, stages, threshold, workers, as_bits=True)
    for lag, block in zip(lags, blocks):
        if block is not None:
            bits[geometry.by_lag[lag]] |= block
    _merge_kernels.symmetrize_bits(bits)
    return (scales, nearest, members, threshold, bits), setup


_labels_from_roots = _ref._labels_from_roots


def search_admissible_pairs(geometry: SparseTaskGeometry, workers: int = 1, setup=None):
    """Stage 1's calibration and searches, returning only what the pooling reads.

    Equivalent to ``calibrate_sparse_scales`` followed by ``same_location_search`` and
    ``cross_location_valley_search`` for every task: the same scales, ``T_NN``, and set of
    queried pairs, but evaluated per lag with whole distance rows and the walks run in
    lockstep. Complete linkage only reads queried pairs at most ``T_NN`` apart (all others
    are +inf there), so only those are kept: arrays (i, j, D) with i < j, each pair once.
    Returns (scales, nearest, members, threshold, pairs, values). ``workers`` > 1 searches the lags in
    that many forked processes; the result does not depend on it.
    """
    scales, nearest, members, threshold, (ei, ej, ed) = setup or _calibrate_and_threshold(geometry)
    if not len(nearest):
        return scales, nearest, members, 0., np.zeros((0, 2), np.int64), np.zeros(0)
    scale_tuple = (scales["proc"], scales["curve"], scales["stage"])
    stages = _LocationStages(geometry)
    keep = np.isfinite(ed) & (ed <= threshold)
    found_i, found_j, found_d = [ei[keep].astype(np.int32)], [ej[keep].astype(np.int32)], [ed[keep]]
    # Lags are independent; results are collected in lag order, so the arrays are the same.
    _, per_lag = _map_lags(geometry, scale_tuple, stages, threshold, workers, as_bits=False)
    for found in per_lag:
        if found is not None:
            found_i.append(found[0]); found_j.append(found[1]); found_d.append(found[2])
    del per_lag
    i = np.concatenate(found_i); j = np.concatenate(found_j); d = np.concatenate(found_d)
    del found_i, found_j, found_d
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    del i, j
    n = len(geometry.tasks)
    from . import _merge_kernels
    if _merge_kernels.AVAILABLE and n * ((n + 63) // 64) * 8 <= BITSET_LINKAGE_MAX_BYTES:
        # The first occurrence of each pair (what np.unique(..., return_index=True) selects) from one
        # compiled pass over a bit matrix; the kept keys are unique, so sorting them gives np.unique's order.
        lo64, hi64 = lo.astype(np.int64), hi.astype(np.int64)
        keep = np.flatnonzero(_merge_kernels.first_occurrence_mask(n, lo64, hi64))
        first = keep[np.argsort(lo64[keep] * n + hi64[keep])]
        del lo64, hi64
    else:
        # np.unique(key, return_index=True): a stable sort, then the first index of each key.
        key = lo.astype(np.int64) * n + hi
        first = np.argsort(key, kind="stable")
        key = key[first]
        first = first[np.r_[True, key[1:] != key[:-1]]] if len(key) else first
        del key
    pairs = np.stack([lo[first], hi[first]], axis=1).astype(np.int64)
    return scales, nearest, members, threshold, pairs, d[first]


def sparse_task_pooling(training: pd.DataFrame | None, target_lag: int, search: str = "batched", workers: int = 1,
                        prototypes=None, **kwargs):
    """Build prototypes, calibrate locally, search sparsely, pool coherently.

    ``search="batched"`` (default) runs the calibration and searches per lag over whole
    distance rows (``search_admissible_pairs``); ``"per_pair"`` runs them one distance at a
    time through the geometry's cache. Both give the same scales, ``T_NN`` and pools.
    """
    if search not in ("batched", "per_pair"):
        raise ValueError(f"search must be 'batched' or 'per_pair', got {search!r}")
    if prototypes is None:  # else built already (e.g. from location chunks: geometry.assemble_task_geometry)
        prototypes = build_task_geometry(training, target_lag, distance_backend="prototypes",
                                         **kwargs)
    if prototypes is None:
        return None
    geometry = SparseTaskGeometry(prototypes.tasks, prototypes.profiles,
                                  prototypes.trajectories, prototypes.stages)
    if search == "batched":
        found, setup = search_admissible_bits(geometry, workers=workers)
        if found is not None:
            # T_NN = 0: complete linkage on the bit matrix (its equal-value case), as from the pair arrays.
            scales, nearest, members, threshold, bits = found
            if bits.any():
                from . import _merge_kernels
                labels = _labels_from_roots(geometry, _merge_kernels.bit_linkage_roots(bits))
            else:
                labels = coherence_preserving_pools(geometry, threshold, pairs=np.zeros((0, 2), np.int64),
                                                    values=np.zeros(0))
            return geometry, labels, threshold, nearest, prototypes
        if stage1_linkage() == "best_candidate" and len(setup[1]):
            from . import stage1_best_candidate
            if stage1_best_candidate.available(geometry, setup[3]):
                labels, _ = stage1_best_candidate.stage1_labels(geometry, setup, workers)
                return geometry, labels, setup[3], setup[1], prototypes
        scales, nearest, members, threshold, pairs, values = search_admissible_pairs(geometry, workers=workers,
                                                                                     setup=setup)
        if not len(nearest):
            labels = np.arange(len(geometry.tasks))
            return geometry, labels, 0., nearest, prototypes
        labels = coherence_preserving_pools(geometry, threshold, pairs=pairs, values=values)
        return geometry, labels, threshold, nearest, prototypes
    scales, nearest, members = calibrate_sparse_scales(geometry)
    if not len(nearest):
        # "RevRoute cannot empirically calibrate a similarity boundary and uses
        # the deterministic no-pooling fallback."
        labels = np.arange(len(geometry.tasks))
        return geometry, labels, 0., nearest, prototypes
    threshold = nearest_neighbor_threshold(nearest)
    for position in range(len(geometry.tasks)):
        same_location_search(geometry, position, threshold)
        cross_location_valley_search(geometry, position, threshold)
    labels = coherence_preserving_pools(geometry, threshold)
    return geometry, labels, threshold, nearest, prototypes
