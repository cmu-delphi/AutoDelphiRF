"""Stage-1 complete linkage without the admissible pairs (opt-in: ``AUTODELPHIRF_STAGE1_LINKAGE=best_candidate``).

Same pools, merge sequence and merge heights as ``clustering._sparse_complete_linkage`` on the pairs
``search_admissible_pairs`` returns, in memory linear in the number of tasks instead of the number of
admissible pairs (which grows with the square of the number of locations: ~2-3 billion for every US county).

1. Walk intervals. The per-lag search runs unchanged but records, instead of the pairs, which stage
   positions of each location each task's walks visited: a walk steps one position at a time, so the
   visits of task u over location g are one contiguous run ``lo[u, g] .. hi[u, g]`` (int16 per task and
   location). (u, v) is then admissible iff D(u, v) is finite and <= T_NN and (u, v) is a pair the
   searches read: same lag, or adjacent observed lags of one location (the calibration's edges), or v
   inside u's run over v's location, or u inside v's run over u's location.
2. Best-candidate linkage. Each active pool keeps its best candidate, the smallest (D_CL, smaller id,
   larger id) over admissible pools -- D_CL the max of D over member pairs, a pool pair admissible only
   if every member pair is -- and a heap of pools by best candidate yields the reference's merge order.
   Merging a and b keeps id min(a, b) (as the reference). Only the merged pool and the pools whose best
   was a or b are searched again: any other pool c keeps its best, since D_CL(c, a u b) =
   max(D_CL(c, a), D_CL(c, b)) is never smaller than either (and ids only disappear).
3. Bound-ordered search. Every admissible pool X of c holds some v admissible with c's first member u0,
   and D_CL(c, X) >= D(u0, v) >= B(u0, v) = sqrt((dp/sp)^2 + (ds/ss)^2), the pair kernel's exact lower
   bound. With a one-dimensional profile, B is the euclidean distance between (profile/sp, stage/ss)
   points, so tasks are bucketed on a grid and visited ring by ring; the search stops when a ring's
   minimum distance exceeds the best value found or T_NN (with a 1e-9 rounding margin). A candidate
   pool is dropped at its first inadmissible member pair or pair above the best value; equal values are
   always evaluated, so ties resolve exactly as in the reference.

Distances are the pair kernel's operations, bit for bit (``_dist``). Needs numba.
"""
from __future__ import annotations

import heapq

import numpy as np

from . import _merge_kernels

MARGIN = 1e-9

if _merge_kernels.AVAILABLE:
    import numba

    @numba.njit(cache=True)
    def record_runs(lo, hi, rows, geo, pos):
        """lo[r, g] = min, hi[r, g] = max of the visited positions."""
        for i in range(len(rows)):
            r = rows[i]; g = geo[i]; p = pos[i]
            if p < lo[r, g]:
                lo[r, g] = p
            if p > hi[r, g]:
                hi[r, g] = p

    @numba.njit(cache=True)
    def _dist(a, b, prof, traj, tlen, tfin, stages, sp, sc, ss, cap):
        """D(a, b) as ``_merge_kernels.pair_distances`` computes it (same operations), or +inf when the
        lower bound already exceeds ``cap`` (then D > cap)."""
        dp = prof.shape[1]
        sq = 0.0
        for k in range(dp):
            d = prof[a, k] - prof[b, k]
            sq += d * d
        p = np.sqrt(sq) / sp
        s = abs(stages[a] - stages[b]) / ss
        L = min(tlen[a], tlen[b])
        if tfin[a] >= L and tfin[b] >= L:
            bound = np.sqrt(p * p + s * s)
            if bound > cap:
                return np.inf
        if L:
            sq = 0.0
            for k in range(L):
                d = traj[a, k] - traj[b, k]
                sq += d * d
            c = np.sqrt(sq) / np.sqrt(np.float64(L)) / sc
        else:
            c = 0.0 / sc
        return np.sqrt(p * p + c * c + s * s)

    @numba.njit(cache=True)
    def _read_by_search(u, v, group, adj, task_geo, pos, lo, hi):
        """Whether the searches read the pair (u, v) (its distance decides admissibility)."""
        if group[u] == group[v]:
            return True
        if adj[u, 0] == v or adj[u, 1] == v:
            return True
        gv = task_geo[v]
        if lo[u, gv] <= pos[v] and pos[v] <= hi[u, gv]:
            return True
        gu = task_geo[u]
        if lo[v, gu] <= pos[u] and pos[u] <= hi[v, gu]:
            return True
        return False

    @numba.njit(cache=True)
    def _pool_value(c, x, head, nxt, best_val, T, group, adj, task_geo, pos, lo, hi,
                    prof, traj, tlen, tfin, stages, sp, sc, ss):
        """D_CL(c, x) if every member pair is admissible and it is at most min(T, best_val), else +inf."""
        cap = min(T, best_val)
        worst = -1.0
        u = head[c]
        while u >= 0:
            w = head[x]
            while w >= 0:
                if not _read_by_search(u, w, group, adj, task_geo, pos, lo, hi):
                    return np.inf
                d = _dist(u, w, prof, traj, tlen, tfin, stages, sp, sc, ss, cap)
                if not (d <= cap):          # +inf, NaN, or above T_NN / the best value
                    return np.inf
                if d > worst:
                    worst = d
                w = nxt[w]
            u = nxt[u]
        return worst

    @numba.njit(cache=True)
    def best_candidate(c, head, nxt, owner, stamp, stamp_id, T, h, gx, gy, on_grid, cell_keys, cell_start,
                       cell_tasks, W, group, adj, task_geo, pos, lo, hi, prof, traj, tlen, tfin, stages, sp, sc, ss):
        """(value, pool) of pool c's best candidate, the smallest (value, min id, max id); (inf, -1) if none."""
        u0 = head[c]
        if not on_grid[u0]:
            return np.inf, -1
        qx = prof[u0, 0] / sp; qy = stages[u0] / ss
        cx = gx[u0]; cy = gy[u0]
        best_val = np.inf; best_x = -1
        r = 0
        while True:
            lim = min(best_val, T)
            if r >= 2 and (r - 1) * h > lim * (1.0 + MARGIN) + MARGIN:
                break
            for ix in range(cx - r, cx + r + 1):
                for iy in range(cy - r, cy + r + 1):
                    if max(abs(ix - cx), abs(iy - cy)) != r:
                        continue
                    key = ix * W + iy
                    k = np.searchsorted(cell_keys, key)
                    if k >= len(cell_keys) or cell_keys[k] != key:
                        continue
                    for j in range(cell_start[k], cell_start[k + 1]):
                        v = cell_tasks[j]
                        x = owner[v]
                        if x == c or stamp[x] == stamp_id:
                            continue
                        dx = prof[v, 0] / sp - qx; dy = stages[v] / ss - qy
                        if np.sqrt(dx * dx + dy * dy) > min(best_val, T) * (1.0 + MARGIN) + MARGIN:
                            continue
                        stamp[x] = stamp_id
                        val = _pool_value(c, x, head, nxt, best_val, T, group, adj, task_geo, pos, lo, hi,
                                          prof, traj, tlen, tfin, stages, sp, sc, ss)
                        if val == np.inf:
                            continue
                        a = min(c, x); b = max(c, x)
                        if best_x < 0 or val < best_val:
                            better = True
                        elif val == best_val:
                            ba = min(c, best_x); bb = max(c, best_x)
                            better = (a < ba) or (a == ba and b < bb)
                        else:
                            better = False
                        if better:
                            best_val = val; best_x = x
            r += 1
            if (r - 1) * h > T * (1.0 + MARGIN) + MARGIN + h:
                break
        return best_val, best_x


def available(geometry, threshold) -> bool:
    """The opt-in path applies: numba, a one-dimensional profile, more than one task and T_NN > 0."""
    profiles = np.asarray(geometry.profiles)
    return bool(_merge_kernels.AVAILABLE) and len(geometry.tasks) > 1 and profiles.ndim == 2 \
        and profiles.shape[1] == 1 and np.isfinite(threshold) and threshold > 0


def walk_runs(geometry, setup, workers: int = 1):
    """(lo, hi, position, task_geo): each task's visited run over each location (lo > hi: none), each
    task's position among its location's stages and its location code."""
    from . import clustering as cl
    scales, _, _, threshold, _ = setup
    stages = cl._LocationStages(geometry)
    if stages.lag.shape[1] >= np.iinfo(np.int16).max:
        raise ValueError("a location has too many stages for int16 runs")
    n, G = len(geometry.tasks), len(stages.geos)
    position = np.empty(n, np.int64)
    for g in range(G):
        position[stages.task[g, :stages.count[g]]] = np.arange(stages.count[g])
    stages.position = position
    lo = np.full((n, G), np.iinfo(np.int16).max, np.int16)
    hi = np.full((n, G), -1, np.int16)
    scale_tuple = (scales["proc"], scales["curve"], scales["stage"])
    lags, runs = cl._map_lags(geometry, scale_tuple, stages, threshold, workers, as_bits=False, runs=True)
    for lag, run in zip(lags, runs):
        tasks = geometry.by_lag[lag]
        lo[tasks], hi[tasks] = run
    return lo, hi, position, stages.task_geo


def best_candidate_linkage(geometry, setup, lo, hi, position, task_geo, h_factor: float = 0.5):
    """Each task's pool root and the merge sequence [(kept, merged, D_CL)], as the compiled linkage."""
    from . import clustering as cl
    scales, _, _, threshold, _ = setup
    sp, sc, ss = float(scales["proc"]), float(scales["curve"]), float(scales["stage"])
    T = float(threshold)
    prof, traj, tlen, tfin, stg = cl._pair_arrays(geometry)
    n = len(geometry.tasks)
    neighbours = cl.LagNeighbours.from_geometry(geometry)
    group = neighbours.group
    adj = np.full((n, 2), -1, np.int64)
    for i, a in enumerate(neighbours.adjacent):
        adj[i, :len(a)] = a
    task_geo = np.asarray(task_geo, np.int64); position = np.asarray(position, np.int64)
    # the plane: tasks with a finite point (any other task has no admissible pair: its D is NaN)
    h = h_factor * T
    x = prof[:, 0] / sp; y = stg / ss
    on_grid = np.isfinite(x) & np.isfinite(y)
    gx = np.zeros(n, np.int64); gy = np.zeros(n, np.int64)
    if on_grid.any():
        gx[on_grid] = np.floor((x[on_grid] - x[on_grid].min()) / h).astype(np.int64)
        gy[on_grid] = np.floor((y[on_grid] - y[on_grid].min()) / h).astype(np.int64)
    W = np.int64(int(gy.max()) + 1_000_000)        # key = gx * W + gy; ring offsets never alias a cell
    idx = np.flatnonzero(on_grid)
    keys = gx[idx] * W + gy[idx]
    order = np.argsort(keys, kind="stable")
    cell_tasks = idx[order].astype(np.int64)
    cell_keys, start = np.unique(keys[order], return_index=True)
    cell_start = np.r_[start, len(cell_tasks)].astype(np.int64)
    cell_keys = cell_keys.astype(np.int64)
    head = np.arange(n, dtype=np.int64); nxt = np.full(n, -1, np.int64); tail = np.arange(n, dtype=np.int64)
    owner = np.arange(n, dtype=np.int64); alive = np.ones(n, bool)
    stamp = np.zeros(n, np.int64); stamp_id = [0]
    best, version, rev, heap = {}, np.zeros(n, np.int64), {}, []

    def set_best(c):
        old = best.get(c)
        if old is not None:
            rev.get(old[2] if old[1] == c else old[1], set()).discard(c)
        version[c] += 1
        stamp_id[0] += 1
        val, other = best_candidate(c, head, nxt, owner, stamp, stamp_id[0], T, h, gx, gy, on_grid, cell_keys,
                                    cell_start, cell_tasks, W, group, adj, task_geo, position, lo, hi,
                                    prof, traj, tlen, tfin, stg, sp, sc, ss)
        if other < 0:
            best[c] = None
            return
        cand = (float(val), min(c, int(other)), max(c, int(other)))
        best[c] = cand
        rev.setdefault(int(other), set()).add(c)
        heapq.heappush(heap, (cand, c, int(version[c])))

    for c in range(n):
        set_best(c)
    merges = []
    while heap:
        cand, c, ver = heapq.heappop(heap)
        if not alive[c] or version[c] != ver or best.get(c) != cand:
            continue
        value, a, b = cand
        if not (alive[a] and alive[b]):
            continue
        affected = (rev.pop(a, set()) | rev.pop(b, set())) - {a, b}
        u = head[b]
        while u >= 0:
            owner[u] = a; u = nxt[u]
        nxt[tail[a]] = head[b]; tail[a] = tail[b]
        alive[b] = False; head[b] = -1
        best.pop(b, None)
        merges.append((a, b, value))
        set_best(a)
        for other in affected:
            if alive[other] and other != a:
                set_best(other)
    return owner, merges


def stage1_labels(geometry, setup, workers: int = 1):
    """Stage-1 pools (numbered as the reference) and the merge sequence, without the admissible pairs."""
    from . import clustering as cl
    lo, hi, position, task_geo = walk_runs(geometry, setup, workers)
    root, merges = best_candidate_linkage(geometry, setup, lo, hi, position, task_geo)
    return cl._labels_from_roots(geometry, root), merges
