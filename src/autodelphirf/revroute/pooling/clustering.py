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
# Shared with the compact backend (``shared.clustering``); re-exported here for the reference API.
from .shared.clustering import (BITSET_LINKAGE_MAX_BYTES, CLOSE_AFTER_UNSUPPORTED, admissible_bits,  # noqa: F401
                              complete_linkage_pools,
                              DENSE_LINKAGE_MAX_TASKS, SparseTaskGeometry, _LocationStages,
                              _dense_complete_linkage, _equal_value_complete_linkage,
                              _labels_from_roots, _lag_rows, _queried_pairs, adjacent_observed_lags,
                              bitset_stage1_available, calibrate_sparse_scales,
                              cross_location_valley_search, nearest_neighbor_threshold,
                              same_location_search, structural_candidates)


def coherence_preserving_pools(geometry: SparseTaskGeometry, threshold: float,
                               method: str = "auto", pairs: np.ndarray | None = None,
                               values: np.ndarray | None = None) -> np.ndarray:
    """Thresholded complete-linkage pools (``shared.clustering.complete_linkage_pools``) with this
    backend's sparse engine; the engines and the dense limit are read from this module at call time."""
    return complete_linkage_pools(geometry, threshold, method, pairs, values,
                                  sparse_linkage=_sparse_complete_linkage,
                                  dense_linkage=_dense_complete_linkage,
                                  equal_value_linkage=_equal_value_complete_linkage,
                                  max_dense_tasks=DENSE_LINKAGE_MAX_TASKS)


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


def _calibrate_and_threshold(geometry: SparseTaskGeometry):
    """``calibrate_sparse_scales`` and ``T_NN`` computed per lag block, with the ``E_0`` pairs.

    Same scales (positive medians of the same raw component values over ``E_0``), same ``m_u`` in
    the same task order, so the same ``T_NN``. Returns (scales, nearest, members, threshold,
    E_0 pairs as (i, j) arrays with their distances).
    """
    lags = sorted(geometry.by_lag)
    raw_parts, edge_i, edge_j, edge_raw_keys = [], [], [], []
    for lag in lags:
        index = geometry.by_lag[lag]
        block = geometry._compute_raw_block((lag, lag))
        p, q = np.triu_indices(len(index), 1)
        raw_parts.append(block[:, p, q].T)
        edge_i.append(index[p]); edge_j.append(index[q])
        following = geometry.adjacent[lag][1]
        if following is not None:
            same_geo = [(geometry.within_lag[a], geometry.within_lag[b], a, b)
                        for geo, stage_map in geometry.by_location.items()
                        if lag in stage_map and following in stage_map
                        for a, b in [(stage_map[lag], stage_map[following])]]
            if same_geo:
                pa, pb, ta, tb = map(np.asarray, zip(*same_geo))
                block = geometry._compute_raw_block((lag, following))
                raw_parts.append(block[:, pa, pb].T)
                edge_i.append(ta); edge_j.append(tb)
    edge_i = np.concatenate(edge_i).astype(np.int64) if edge_i else np.zeros(0, np.int64)
    edge_j = np.concatenate(edge_j).astype(np.int64) if edge_j else np.zeros(0, np.int64)
    if not len(edge_i):
        return {"proc": 1., "curve": 1., "stage": 1.}, np.array([]), [], 0., (edge_i, edge_j, np.zeros(0))
    raw = np.vstack(raw_parts)
    scales = {name: _positive_median(raw[:, column])
              for column, name in enumerate(("proc", "curve", "stage"))}
    geometry.scales = scales
    scale_tuple = (scales["proc"], scales["curve"], scales["stage"])
    # Distances of the E_0 pairs and m_u = min over N_0(u), per task in position order.
    # m_u is Python's min() over N_0(u) in structural_candidates order (same-lag tasks, then
    # the previous and the following lag of the same location): NaN when the FIRST of them is
    # NaN (nothing compares below NaN), otherwise the smallest non-NaN value. So the minimum
    # here ignores NaN (fmin), and the first candidate's value is kept to restore that case.
    n = len(geometry.tasks)
    edge_d = np.empty(len(edge_i))
    nearest_by_task = np.full(n, np.inf)
    has_neighbour = np.zeros(n, bool)
    first_value = np.full(n, np.nan)
    first_known = np.zeros(n, bool)   # the first candidate is a same-lag task
    adjacent_seen = np.zeros(n, bool)  # an adjacent-lag candidate was met (lags ascending)
    offset = 0
    for lag in lags:
        index = geometry.by_lag[lag]
        block = geometry._scaled_distances(geometry._compute_raw_block((lag, lag)), scale_tuple)
        p, q = np.triu_indices(len(index), 1)
        edge_d[offset:offset + len(p)] = block[p, q]
        offset += len(p)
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
                edge_d[offset:offset + len(values)] = values
                offset += len(values)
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
    return scales, nearest, members, nearest_neighbor_threshold(nearest), (edge_i, edge_j, edge_d)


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
        value = D[rows["row"][idx], task]
        visited.append((rows["row"][idx], task, value))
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


def _search_lag(geometry, lag, scale_tuple, stages, threshold):
    """One lag of ``search_admissible_pairs``: its queried pairs within ``threshold`` as (i, j, D)."""
    tasks = geometry.by_lag[lag]
    D = _lag_rows(geometry, lag, scale_tuple)
    visited = []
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
        centre_value = D[r, centre_task]
        visited.append((r, centre_task, centre_value))
        for step in (1, -1):
            first = a + step
            inside = (first >= 0) & (first < stages.count[g])
            idx = np.flatnonzero(inside)
            first_task = stages.task[g[idx], first[idx]]
            first_value = D[r[idx], first_task]
            visited.append((r[idx], first_task, first_value))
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
    if visited:
        vr = np.concatenate([v[0] for v in visited]); vt = np.concatenate([v[1] for v in visited])
        vd = np.concatenate([v[2] for v in visited])
        ok = np.isfinite(vd) & (vd <= threshold)
        return tasks[vr[ok]], vt[ok], vd[ok]
    return None


_SEARCH_JOB = None  # (geometry, scale_tuple, stages, threshold, as_bits) shared with forked workers


def _search_lag_job(lag):
    geometry, scale_tuple, stages, threshold, as_bits = _SEARCH_JOB
    found = _search_lag(geometry, lag, scale_tuple, stages, threshold)
    if not as_bits:
        return found
    # One lag's admissible pairs as bit rows (its tasks x all tasks): ~2 MB instead of the pair arrays.
    from .shared import _merge_kernels
    tasks = geometry.by_lag[lag]
    words = (len(geometry.tasks) + 63) >> 6
    if found is None:
        return None
    local = np.searchsorted(tasks, found[0])  # tasks of a lag are sorted, found[0] are among them
    return _merge_kernels.rows_to_bits(len(tasks), words, local.astype(np.int64), found[1].astype(np.int64))


def _map_lags(geometry, scale_tuple, stages, threshold, workers, as_bits):
    """Each lag's search result, in lag order (forked processes when ``workers`` > 1)."""
    global _SEARCH_JOB
    lags = sorted(geometry.by_lag)
    workers = min(int(workers or 1), len(lags))
    _SEARCH_JOB = (geometry, scale_tuple, stages, threshold, as_bits)
    try:
        if workers > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(workers) as pool:
                return lags, pool.map(_search_lag_job, lags, chunksize=1)
        return lags, [_search_lag_job(lag) for lag in lags]
    finally:
        _SEARCH_JOB = None


def search_admissible_bits(geometry: SparseTaskGeometry, workers: int = 1, setup=None):
    """``shared.clustering.admissible_bits`` with this backend's calibration and lag searches."""
    return admissible_bits(geometry, workers, setup, calibrate=_calibrate_and_threshold, map_lags=_map_lags)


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
    found_i, found_j, found_d = [ei[keep]], [ej[keep]], [ed[keep]]
    # Lags are independent; results are collected in lag order, so the arrays are the same.
    _, per_lag = _map_lags(geometry, scale_tuple, stages, threshold, workers, as_bits=False)
    for found in per_lag:
        if found is not None:
            found_i.append(found[0]); found_j.append(found[1]); found_d.append(found[2])
    i = np.concatenate(found_i).astype(np.int64); j = np.concatenate(found_j).astype(np.int64)
    d = np.concatenate(found_d)
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    n = len(geometry.tasks)
    key = lo * n + hi
    from .shared import _merge_kernels
    if _merge_kernels.AVAILABLE and n * ((n + 63) // 64) * 8 <= BITSET_LINKAGE_MAX_BYTES:
        # The first occurrence of each pair (what np.unique(..., return_index=True) selects) from one
        # compiled pass over a bit matrix; the kept keys are unique, so sorting them gives np.unique's order.
        keep = np.flatnonzero(_merge_kernels.first_occurrence_mask(n, lo, hi))
        first = keep[np.argsort(key[keep])]
    else:
        _, first = np.unique(key, return_index=True)
    pairs = np.stack([lo[first], hi[first]], axis=1)
    return scales, nearest, members, threshold, pairs, d[first]


def sparse_task_pooling(training: pd.DataFrame, target_lag: int, search: str = "batched", workers: int = 1,
                        **kwargs):
    """Build prototypes, calibrate locally, search sparsely, pool coherently.

    ``search="batched"`` (default) runs the calibration and searches per lag over whole
    distance rows (``search_admissible_pairs``); ``"per_pair"`` runs them one distance at a
    time through the geometry's cache. Both give the same scales, ``T_NN`` and pools.
    """
    if search not in ("batched", "per_pair"):
        raise ValueError(f"search must be 'batched' or 'per_pair', got {search!r}")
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
                from .shared import _merge_kernels
                labels = _labels_from_roots(geometry, _merge_kernels.bit_linkage_roots(bits))
            else:
                labels = coherence_preserving_pools(geometry, threshold, pairs=np.zeros((0, 2), np.int64),
                                                    values=np.zeros(0))
            return geometry, labels, threshold, nearest, prototypes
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
