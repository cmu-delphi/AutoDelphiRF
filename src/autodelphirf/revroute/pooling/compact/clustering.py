"""Adaptive pooling for location and reporting-lag combinations."""
from __future__ import annotations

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
CLOSE_AFTER_UNSUPPORTED = 2


def adjacent_observed_lags(lags) -> dict[int, tuple[int | None, int | None]]:
    """``(lag-, lag+)`` in OBSERVED release-lag order, not day adjacency."""
    ordered = sorted({int(x) for x in lags})
    out = {}
    for position, lag in enumerate(ordered):
        out[lag] = (ordered[position - 1] if position > 0 else None,
                    ordered[position + 1] if position + 1 < len(ordered) else None)
    return out


class SparseTaskGeometry:
    """Task prototypes with distances evaluated and cached on demand.

    Every queried unordered pair is cached, so a reverse anchor never
    recomputes a distance. Lag blocks are evaluated with vectorized kernels;
    within a block the values are exactly the scalar definitions.
    """

    def __init__(self, tasks, profiles, trajectories, stages):
        self.tasks = list(tasks)
        self.profiles = np.asarray(profiles, float)
        self.trajectories = [np.asarray(x, float) for x in trajectories]
        self.stages = np.asarray(stages, float)
        self.index = {task: i for i, task in enumerate(self.tasks)}
        self.lags = np.array([lag for _, lag in self.tasks], int)
        self.by_lag: dict[int, np.ndarray] = {
            int(lag): np.flatnonzero(self.lags == lag) for lag in np.unique(self.lags)}
        # Position of each task WITHIN its lag group. Without this, every
        # distance evaluation did a linear scan of the group's index array.
        self.within_lag: dict[int, int] = {}
        for lag, index in self.by_lag.items():
            for offset, position in enumerate(index):
                self.within_lag[int(position)] = offset
        self.by_location: dict[str, dict[int, int]] = {}
        for position, (geo, lag) in enumerate(self.tasks):
            self.by_location.setdefault(geo, {})[int(lag)] = position
        self.adjacent = adjacent_observed_lags(self.lags)
        # Sorted observed stages per location, precomputed once. The searches
        # previously re-sorted these per (anchor, location): 3,356 anchors x 56
        # locations = ~188k redundant sorts of a ~60-element list on chng.
        self.stages_of: dict[str, list[int]] = {
            geo: sorted(stage_map) for geo, stage_map in self.by_location.items()}
        self.scales = {"proc": 1., "curve": 1., "stage": 1.}
        self._cache: dict[tuple[int, int], float] = {}
        self._blocks: dict[tuple[int, int], np.ndarray] = {}
        # Scaled distances per lag pair, built from the raw blocks in one pass; reset whenever the
        # component scales change (see _distance_block).
        self._distance_blocks: dict[tuple[int, int], np.ndarray] = {}
        self._distance_scales: tuple | None = None
        self.queried: set[tuple[int, int]] = set()

    # -- raw component blocks, vectorized per lag pair ---------------------
    def _compute_raw_block(self, key: tuple[int, int]) -> np.ndarray:
        """The three raw components for lag pair ``key`` (smaller lag first), uncached."""
        a_index, b_index = self.by_lag[key[0]], self.by_lag[key[1]]
        proc = cdist(self.profiles[a_index], self.profiles[b_index], metric="euclidean")
        left = np.vstack([self.trajectories[i] for i in a_index])
        right = np.vstack([self.trajectories[i] for i in b_index])
        common_length = min(left.shape[1], right.shape[1])
        curve = (cdist(left[:, :common_length], right[:, :common_length], metric="euclidean")
                 / np.sqrt(common_length)) if common_length else np.zeros((len(a_index), len(b_index)))
        stage = np.abs(self.stages[a_index][:, None] - self.stages[b_index][None, :])
        return np.stack([proc, curve, stage])

    @staticmethod
    def _scaled_distances(block: np.ndarray, scales: tuple) -> np.ndarray:
        """``sqrt(sum((raw / scales) ** 2))`` elementwise, components added first to last."""
        scaled = block / np.array(scales, float)[:, None, None]
        squared = scaled ** 2
        return np.sqrt(squared[0] + squared[1] + squared[2])

    def _raw_blocks(self, left_lag: int, right_lag: int):
        key = (min(left_lag, right_lag), max(left_lag, right_lag))
        if key not in self._blocks:
            self._blocks[key] = self._compute_raw_block(key)
        return key, self._blocks[key]

    def raw_components(self, i: int, j: int) -> np.ndarray:
        key, block = self._raw_blocks(int(self.lags[i]), int(self.lags[j]))
        if int(self.lags[i]) == key[0]:
            p, q = self.within_lag[i], self.within_lag[j]
        else:
            p, q = self.within_lag[j], self.within_lag[i]
        return block[:, p, q]

    def _distance_block(self, left_lag: int, right_lag: int):
        """``D_task`` for every pair of one lag-pair block, from its raw components.

        Element (p, q) is computed with the same operations, in the same order, as the
        single-pair form ``sqrt(sum((raw / scales) ** 2))``: elementwise division and square,
        then the three components added first to last, then the square root. So each value is
        bit-identical to computing that pair alone.
        """
        scales = (self.scales["proc"], self.scales["curve"], self.scales["stage"])
        if scales != self._distance_scales:
            self._distance_blocks = {}
            self._distance_scales = scales
        key, block = self._raw_blocks(left_lag, right_lag)
        if key not in self._distance_blocks:
            self._distance_blocks[key] = self._scaled_distances(block, scales)
        return key, self._distance_blocks[key]

    def distance(self, i: int, j: int) -> float:
        """``D_task(u, v)``, cached, counting the pair as queried."""
        if i == j:
            return 0.
        key = (min(i, j), max(i, j))
        self.queried.add(key)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        block_key, block = self._distance_block(int(self.lags[i]), int(self.lags[j]))
        if int(self.lags[i]) == block_key[0]:
            p, q = self.within_lag[i], self.within_lag[j]
        else:
            p, q = self.within_lag[j], self.within_lag[i]
        value = float(block[p, q])
        self._cache[key] = value
        return value

    def cached(self, i: int, j: int) -> float | None:
        if i == j:
            return 0.
        return self._cache.get((min(i, j), max(i, j)))


def structural_candidates(geometry: SparseTaskGeometry, position: int) -> list[int]:
    """``N_0(u)``: same lag in other locations, plus adjacent lags same location."""
    geo, lag = geometry.tasks[position]
    same_lag = [int(x) for x in geometry.by_lag.get(int(lag), ()) if int(x) != position]
    out = list(same_lag)
    previous, following = geometry.adjacent.get(int(lag), (None, None))
    for neighbour in (previous, following):
        if neighbour is None:
            continue
        candidate = geometry.by_location.get(geo, {}).get(int(neighbour))
        if candidate is not None:
            out.append(int(candidate))
    return out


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


def calibrate_sparse_scales(geometry: SparseTaskGeometry) -> tuple[dict, np.ndarray, list]:
    """Local scales on ``E_0`` and the nearest-neighbour values ``m_u``.

    Scales are the median POSITIVE raw component distance over ``E_0`` only --
    "it puts all three components on the scale of plausible local analogues,
    which is the same regime used to define T_NN, while avoiding an otherwise
    quadratic all-pairs preprocessing step".
    """
    edges, candidates = set(), {}
    for position in range(len(geometry.tasks)):
        neighbours = structural_candidates(geometry, position)
        if neighbours:
            candidates[position] = neighbours
            for other in neighbours:
                edges.add((min(position, other), max(position, other)))
    if not edges:
        return {"proc": 1., "curve": 1., "stage": 1.}, np.array([]), []
    raw = np.vstack([geometry.raw_components(i, j) for i, j in sorted(edges)])
    scales = {name: _positive_median(raw[:, column])
              for column, name in enumerate(("proc", "curve", "stage"))}
    geometry.scales = scales
    # m_u = min over N_0(u); the pairs are already blocked, so this is cheap.
    nearest, members = [], []
    for position, neighbours in candidates.items():
        nearest.append(min(geometry.distance(position, other) for other in neighbours))
        members.append(position)
    return scales, np.asarray(nearest, float), members


def nearest_neighbor_threshold(nearest: np.ndarray) -> float:
    """``T_NN = Q3 + 1.5 IQR`` of the sparse nearest-neighbour distribution."""
    nearest = np.asarray(nearest, float)
    nearest = nearest[np.isfinite(nearest)]
    if not len(nearest):
        return 0.
    q1, q3 = np.quantile(nearest, [.25, .75])
    value = float(q3 + 1.5 * (q3 - q1))
    return value if np.isfinite(value) else 0.


def same_location_search(geometry: SparseTaskGeometry, position: int, threshold: float) -> None:
    """Search each same-location direction until two CONSECUTIVE misses."""
    geo, lag = geometry.tasks[position]
    stages = geometry.stages_of.get(geo, [])
    if int(lag) not in geometry.by_location.get(geo, {}):
        return
    origin = stages.index(int(lag))
    for step in (1, -1):
        misses = 0
        cursor = origin + step
        while 0 <= cursor < len(stages):
            other = geometry.by_location[geo][stages[cursor]]
            misses = 0 if geometry.distance(position, other) <= threshold else misses + 1
            if misses >= CLOSE_AFTER_UNSUPPORTED:
                break
            cursor += step


def cross_location_valley_search(geometry: SparseTaskGeometry, position: int,
                                 threshold: float) -> None:
    """Directional single-valley search toward each other location.

    A direction whose first adjacent comparison does not improve on the centre
    is closed immediately. A descending direction is followed while it may
    still reach a lower valley, and closes only once two consecutive queried
    distances each exceed ``T_NN`` and fail to improve the running minimum. A
    comparison that improves the minimum is never a miss, even above ``T_NN``.
    """
    geo, lag = geometry.tasks[position]
    for other_geo, stage_map in geometry.by_location.items():
        if other_geo == geo:
            continue
        stages = geometry.stages_of[other_geo]
        if not stages:
            continue
        centre = stage_map.get(int(lag))
        if centre is not None:
            centre_distance = geometry.distance(position, centre)
            anchor = stages.index(int(lag))
            for step in (1, -1):
                cursor = anchor + step
                if not (0 <= cursor < len(stages)):
                    continue
                first = geometry.distance(position, stage_map[stages[cursor]])
                # Non-descending: closed immediately by the single-valley rule.
                if not first < centre_distance:
                    continue
                # The first step improved on the centre, so it is not a miss.
                running, previous_miss = first, False
                cursor += step
                while 0 <= cursor < len(stages):
                    value = geometry.distance(position, stage_map[stages[cursor]])
                    miss = value > threshold and not value < running
                    running = min(running, value)
                    if miss and previous_miss:
                        break
                    previous_miss = miss
                    cursor += step
        else:
            # No centre: start at the nearest available comparison each side and
            # apply the same two-consecutive-miss rule once a running minimum
            # exists.
            below = [x for x in stages if x < int(lag)]
            above = [x for x in stages if x > int(lag)]
            for sequence in ([below[-1::-1]] if below else []) + ([above] if above else []):
                running, previous_miss = np.inf, False
                for stage in sequence:
                    value = geometry.distance(position, stage_map[stage])
                    miss = value > threshold and not value < running
                    running = min(running, value)
                    if miss and previous_miss:
                        break
                    previous_miss = miss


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
    tie-order independent, and on this geometry ties dominate: on nhsn28
    fold 19, 30,263 of 38,919 admissible pairs are exactly zero (identical
    prototypes) and only 1,553 of the values are distinct. Merging a
    different zero-distance pair reshapes every later pool diameter, so the
    same rule reaches a different partition: 399 admissible merges (K=112)
    under the spec's ordering against 379 (K=132) under scipy's internal one,
    with the first 276 merges identical and the divergence starting at a
    0 vs 1e-9 tie. The scipy answer also moved with the finite sentinel used
    for unqueried pairs (K=132/134/136 at 2x/10x/1000x T_NN), so it was not a
    well-defined target. Both partitions honour max D_task <= T_NN, so the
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


def _queried_pairs(geometry: SparseTaskGeometry):
    """The geometry's cache of queried pairs as arrays (i, j) and distances."""
    cache = geometry._cache
    pairs = np.fromiter((x for key in cache for x in key), dtype=np.int64,
                        count=2 * len(cache)).reshape(-1, 2)
    values = np.fromiter(cache.values(), dtype=float, count=len(cache))
    return pairs, values


#: Up to this many tasks the stage-1 complete linkage uses the dense pool-pair matrix (200 MB at
#: 5,000 tasks); above it, the sparse heap. Both give identical pools: dense was faster at 3,552
#: tasks (3.7 s vs 4.4 s), sparse at 7,104 (21 s vs 26 s) and 23,495 (515 s vs 1,546 s).
DENSE_LINKAGE_MAX_TASKS = 5000


#: Largest adjacency bit matrix (bytes) for the compiled equal-value linkage; larger problems use arrays.
BITSET_LINKAGE_MAX_BYTES = 1 << 30


def _equal_value_complete_linkage(geometry: SparseTaskGeometry, pairs: np.ndarray) -> np.ndarray:
    """Complete linkage when every admissible pair has the same distance (HSA: all exactly 0).

    The same merges as the heap: no merge changes a pair's linkage (the max of equal values), so
    nothing is ever pushed and pairs are taken in (smaller id, larger id) order. Pool ``i``'s turn
    comes after every pool with a smaller id; a larger-id pool is still a single task then (it
    merges only on its own turn) unless it was absorbed. So in id order, each surviving pool
    absorbs, in increasing order, every surviving larger task admissible to all its members: the
    candidates are the intersection of its members' admissible neighbour sets, updated after each
    merge. Sorted neighbour arrays make each step one ``np.intersect1d``.
    """
    n = len(geometry.tasks)
    from . import _merge_kernels
    if _merge_kernels.AVAILABLE and n * ((n + 63) // 64) * 8 <= BITSET_LINKAGE_MAX_BYTES:
        # Compiled, on an adjacency bit matrix (no sort of the pairs); the same absorption order.
        root = _merge_kernels.equal_value_linkage_roots(n, np.ascontiguousarray(pairs[:, 0], np.int64),
                                                        np.ascontiguousarray(pairs[:, 1], np.int64))
        return _labels_from_roots(geometry, root)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int64)
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int64)
    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]
    keep = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]  # each pair once per row
    rows, cols = rows[keep], cols[keep]
    start = np.searchsorted(rows, np.arange(n + 1))
    alive = np.ones(n, bool)
    members = {i: [i] for i in range(n)}
    for i in range(n):
        if not alive[i]:
            continue
        common = cols[start[i]:start[i + 1]]
        last = i
        while True:
            later = common[common > last]
            later = later[alive[later]]
            if not len(later):
                break
            j = int(later[0])
            members[i].append(j)
            del members[j]
            alive[j] = False
            common = np.intersect1d(common, cols[start[j]:start[j + 1]], assume_unique=True)
            last = j
    labels = np.zeros(n, int)
    for new_label, key in enumerate(sorted(members, key=lambda k: sorted(
            geometry.tasks[t] for t in members[k]))):
        for member in members[key]:
            labels[member] = new_label
    return labels


def _dense_complete_linkage(geometry: SparseTaskGeometry, threshold: float,
                            pairs: np.ndarray | None = None, values: np.ndarray | None = None) -> np.ndarray:
    """Greedy complete linkage on the full pool-pair matrix (see coherence_preserving_pools)."""
    n = len(geometry.tasks)
    if n <= 1:
        return np.zeros(max(n, 0), int)
    if pairs is None:
        pairs, values = _queried_pairs(geometry)
    if not len(pairs):
        return np.arange(n)
    admissible = np.isfinite(values) & (values <= threshold)
    linkage_matrix = np.full((n, n), np.inf)
    rows, columns = pairs[admissible, 0], pairs[admissible, 1]
    linkage_matrix[rows, columns] = values[admissible]
    linkage_matrix[columns, rows] = values[admissible]
    np.fill_diagonal(linkage_matrix, np.inf)
    members = {i: [i] for i in range(n)}
    # Row minima and their first columns stand in for np.argmin over the flattened matrix: the
    # flattened argmin is the first row holding the smallest row minimum, at that row's first
    # minimal column -- the same (a, b) and so the same tie rule. After merging b into a, only
    # row a and rows whose minimum sat in column a or b can change (column a only increases,
    # column b becomes inf), so only those rows are rescanned.
    row_min = linkage_matrix.min(axis=1)
    row_arg = linkage_matrix.argmin(axis=1)
    while True:
        a = int(np.argmin(row_min))
        b = int(row_arg[a])
        best = linkage_matrix[a, b]
        if not np.isfinite(best) or best > threshold:
            break
        if a > b:
            a, b = b, a
        np.maximum(linkage_matrix[a], linkage_matrix[b], out=linkage_matrix[a])
        linkage_matrix[:, a] = linkage_matrix[a]
        linkage_matrix[b, :] = np.inf
        linkage_matrix[:, b] = np.inf
        linkage_matrix[a, a] = np.inf
        members[a] = members[a] + members.pop(b)
        stale = np.flatnonzero((row_arg == a) | (row_arg == b))
        stale = np.union1d(stale, [a, b])
        row_min[stale] = linkage_matrix[stale].min(axis=1)
        row_arg[stale] = linkage_matrix[stale].argmin(axis=1)
    labels = np.zeros(n, int)
    for new_label, key in enumerate(sorted(members, key=lambda k: sorted(
            geometry.tasks[i] for i in members[k]))):
        for member in members[key]:
            labels[member] = new_label
    return labels


#: Run the sparse complete linkage compiled on adjacency arrays (same merges, same pools) when numba is
#: available; the dict version below is the reference.
COMPILED_LINKAGE = True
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
    if COMPILED_LINKAGE and _merge_kernels.AVAILABLE:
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


def enforce_minimum_pool_rows(geometry: SparseTaskGeometry, labels, task_rows,
                              minimum: int) -> np.ndarray:
    """Merge pools with fewer than ``minimum`` training rows into a neighbour.

    The similarity pooling never looks at sample size, so a task unlike every
    neighbour (ILINet lag 0: 27 weekly rows) is fitted alone. Here the pool
    with the fewest rows below ``minimum`` is merged into the candidate pool at
    the smallest complete-linkage distance, until every pool reaches
    ``minimum`` or has no candidate. Candidates are the pools holding a
    structural neighbour (``N_0``) of any member, so a pool grows along the
    same lag across locations or to adjacent lags in the same location. The
    merge ignores ``T_NN``: it trades the coherence bound for sample size.
    Ties go to the lowest sorted task identifiers, as in the agglomeration.
    """
    labels = np.asarray(labels, int)
    task_rows = np.asarray(task_rows, int)
    if minimum <= 0 or len(labels) <= 1:
        return labels
    members = {int(label): sorted(np.flatnonzero(labels == label).tolist())
               for label in np.unique(labels)}
    rows = {label: int(task_rows[index].sum()) for label, index in members.items()}

    def order(label):
        return (rows[label], sorted(geometry.tasks[i] for i in members[label]))

    blocked = set()
    while True:
        small = [label for label in members if rows[label] < minimum and label not in blocked]
        if not small:
            break
        label = min(small, key=order)
        owner = {i: key for key, index in members.items() for i in index}
        candidates = {owner[other] for i in members[label]
                      for other in structural_candidates(geometry, i)} - {label}
        if not candidates:
            blocked.add(label)
            continue
        distance = {other: max(geometry.distance(i, j) for i in members[label]
                               for j in members[other]) for other in candidates}
        chosen = min(candidates, key=lambda other: (
            distance[other], sorted(geometry.tasks[i] for i in members[other])))
        members[chosen] = sorted(members[chosen] + members.pop(label))
        rows[chosen] += rows.pop(label)
        blocked.discard(chosen)
    out = np.zeros(len(labels), int)
    for new_label, key in enumerate(sorted(members, key=lambda k: sorted(
            geometry.tasks[i] for i in members[k]))):
        out[members[key]] = new_label
    return out


class _LocationStages:
    """Each location's observed stages as padded arrays: task index and lag per stage position."""

    def __init__(self, geometry: SparseTaskGeometry):
        self.geos = list(geometry.by_location)
        self.code = {geo: k for k, geo in enumerate(self.geos)}
        width = max(len(geometry.stages_of[geo]) for geo in self.geos)
        self.count = np.array([len(geometry.stages_of[geo]) for geo in self.geos], np.int64)
        self.task = np.full((len(self.geos), width), -1, np.int64)
        self.lag = np.full((len(self.geos), width), np.iinfo(np.int64).max, np.int64)
        for k, geo in enumerate(self.geos):
            stages = geometry.stages_of[geo]
            self.lag[k, :len(stages)] = stages
            self.task[k, :len(stages)] = [geometry.by_location[geo][stage] for stage in stages]
        self.task_geo = np.array([self.code[geo] for geo, _ in geometry.tasks], np.int64)


def _lag_rows(geometry: SparseTaskGeometry, lag: int, scales: tuple) -> np.ndarray:
    """``D_task`` from every task at ``lag`` to every task: the values ``geometry.distance`` returns.

    Each lag-pair block is computed as ``_distance_block`` computes it (smaller lag first, same
    operations) and transposed when ``lag`` is the larger one, so every value is bit-identical.
    Blocks are not cached: a full HSA geometry has ~1,200 lag pairs of 673 x 673 x 3 values.
    """
    rows = geometry.by_lag[lag]
    out = np.empty((len(rows), len(geometry.tasks)))
    for other, columns in geometry.by_lag.items():
        key = (min(lag, other), max(lag, other))
        block = geometry._scaled_distances(geometry._compute_raw_block(key), scales)
        out[:, columns] = block if lag == key[0] else block.T
    return out


#: Evaluate only the distances the stage-1 walks request (compiled, with lower-bound pruning) instead
#: of one lag's tasks x all tasks; used after a per-geometry check that it reproduces ``_lag_rows``.
PAIR_DISTANCES = True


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
        if PAIR_DISTANCES and _merge_kernels.AVAILABLE and _pair_distances_verified(geometry, scales):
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


def bitset_stage1_available(n_tasks: int) -> bool:
    """The compiled bit-matrix stage 1 (numba, and the n x n bit matrix within its memory limit)."""
    from . import _merge_kernels
    return bool(_merge_kernels.AVAILABLE) and n_tasks > 1 and \
        n_tasks * ((n_tasks + 63) // 64) * 8 <= BITSET_LINKAGE_MAX_BYTES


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


def _labels_from_roots(geometry, root):
    """Pool labels from each task's pool root, numbered as ``_equal_value_complete_linkage`` numbers them."""
    members = {}
    for t in range(len(root)):
        members.setdefault(int(root[t]), []).append(t)
    labels = np.zeros(len(root), int)
    for new_label, key in enumerate(sorted(members, key=lambda k: sorted(geometry.tasks[t] for t in members[k]))):
        for member in members[key]:
            labels[member] = new_label
    return labels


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


def stage1_linkage() -> str:
    """The Stage-1 linkage: ``AUTODELPHIRF_STAGE1_LINKAGE`` = ``pairs`` (default: the admissible pairs are
    stored and linked by ``_sparse_complete_linkage``) or ``best_candidate`` (opt-in, the same pools without
    storing the pairs: ``stage1_best_candidate``; used where it applies, see its ``available``)."""
    import os
    value = os.environ.get("AUTODELPHIRF_STAGE1_LINKAGE", "pairs")
    if value not in ("pairs", "best_candidate"):
        raise ValueError(f"AUTODELPHIRF_STAGE1_LINKAGE must be 'pairs' or 'best_candidate', got {value!r}")
    return value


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
