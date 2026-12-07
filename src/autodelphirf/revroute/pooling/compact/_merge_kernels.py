"""Optional compiled kernels for BV-Pinball-Q merge scoring (numba).

``delta_batch_sparse(model, sa, scs, tau)`` returns exactly what ``bv_pinball._exact_delta_batch_numpy``
returns for the sparse representation: every value goes through the same floating-point operations in
the same order (merged CDF, window, order-statistic masses from scipy's ``betainc``, risk terms), and
each candidate's two risk sums replicate ``ndarray.sum()``: numpy's pairwise summation within
buffer-sized chunks (``np.getbufsize()`` elements), the chunk sums added in order. numba is an
optional dependency: without it, or with ``AUTODELPHIRF_NUMBA=0``, the pure-numpy path is used.
"""
from __future__ import annotations

from .. import _merge_kernels as _ref   # definitions identical to the reference module are taken from it
import os

import numpy as np

try:  # optional
    if os.environ.get("AUTODELPHIRF_NUMBA", "1") == "0":
        raise ImportError("disabled by AUTODELPHIRF_NUMBA=0")
    import numba
    AVAILABLE = True
except Exception:  # pragma: no cover - not installed, disabled, or an install that fails to load
    import numba
    AVAILABLE = False


if AVAILABLE:
    _pairwise = _ref._pairwise

    _numpy_sum = _ref._numpy_sum

    from numba.core import cgutils as _cgutils
    from numba.extending import intrinsic as _intrinsic

    _as_voidptr = _ref._as_voidptr

    _view_i64 = _ref._view_i64

    _view_f64 = _ref._view_f64

    _running_at = _ref._running_at

    _windows = _ref._windows

    _F_at = _ref._F_at

    _first_reaching = _ref._first_reaching

    _window_one = _ref._window_one


    _risk_sums = _ref._risk_sums


    _windows_bsearch_views = _ref._windows_bsearch_views

    _risk_sums_views = _ref._risk_sums_views

    # scipy's compiled betainc (the function behind the scipy.special.betainc ufunc), callable from numba.
    try:
        import ctypes as _ctypes
        from numba.extending import get_cython_function_address as _cython_address
        _betainc_c = _ref._betainc_c
        HAVE_C_BETAINC = True
    except Exception:  # pragma: no cover - a scipy without the exported function
        HAVE_C_BETAINC = False

    if HAVE_C_BETAINC:
        _betainc_many = _ref._betainc_many

        _clip01 = _ref._clip01

        _delta_fused = _ref._delta_fused

    @numba.njit(cache=True)
    def _prev_union(idxA, idxC, b):
        """The largest union point (of the two sorted supports) below grid index b, or -1."""
        prev = -1
        ia = np.searchsorted(idxA, b, side="left")
        if ia > 0:
            prev = idxA[ia - 1]
        ic = np.searchsorted(idxC, b, side="left")
        if ic > 0 and idxC[ic - 1] > prev:
            prev = idxC[ic - 1]
        return prev

    @numba.njit(cache=True)
    def _risk_norm(grid, tau, idx, cw, cwx, tw, twx, j):
        """Normalized pinball risk of a reference at grid index j, from its running sums (O(log n))."""
        x = grid[j]
        if j > 0:
            w, wx = _running_at(idx, cw, cwx, j - 1)
        else:
            w, wx = 0.0, 0.0
        return (tau * (twx - x * tw) - (wx - x * w)) / tw

    if HAVE_C_BETAINC:
        @numba.njit(cache=False)  # calls scipy through a function pointer: not cacheable on disk
        def _delta_bound_sums_bs(grid, tau, idxA, cwA, cwxA, twA, twxA, a_idx, a_cw, a_cwx, lens, pa, pb, denom,
                                 lo_b, hi_b, aa, bb, twC, twxC, qA, qvA, qC, qvC, segments, todo, sumA, sumC,
                                 supA, supC):
            """Lower bounds of the two window sums of ``_delta_fused``, ``sum_i m_i r_i >= sum_run M_run min_run r``,
            without walking the window: run boundaries by binary search on the merged
            CDF at evenly spaced levels between its values at the window ends, each run's first and last
            union points by binary search, risks there from the running sums. O(segments log n) per
            candidate. Only candidates with ``todo[c]`` are computed."""
            nA = len(idxA)
            for c in range(len(pa)):
                if not todo[c]:
                    continue
                sumA[c] = 0.0; sumC[c] = 0.0; supA[c] = 0.0; supC[c] = 0.0
                s1 = lens[c]
                idxC = _view_i64(a_idx[c], s1); cwC = _view_f64(a_cw[c], s1); cwxC = _view_f64(a_cwx[c], s1)
                if nA == 0 and s1 == 0:
                    continue
                umin = idxA[0] if nA else idxC[0]
                if s1 > 0 and idxC[0] < umin:
                    umin = idxC[0]
                umax = idxA[nA - 1] if nA else idxC[s1 - 1]
                if s1 > 0 and idxC[s1 - 1] > umax:
                    umax = idxC[s1 - 1]
                u0 = _first_reaching(lo_b[c], umin, umax, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c])
                if u0 > umax:
                    continue
                u1 = _first_reaching(hi_b[c], umin, umax, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c])
                if u1 > umax:
                    u1 = umax
                if u1 < u0:
                    continue
                prev = _prev_union(idxA, idxC, u0)
                Fprev = _F_at(prev, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c]) if prev >= 0 else 0.0
                prevB = _betainc_c(aa[c], bb[c], _clip01(Fprev), 0)
                F0 = _F_at(u0, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c])
                F1 = _F_at(u1, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c])
                start = u0
                sa_ = 0.0; sc_ = 0.0; ha_ = 0.0; hc_ = 0.0
                for g in range(1, segments + 1):
                    if g < segments:
                        level = F0 + (F1 - F0) * g / segments
                        end = _first_reaching(level, start, u1, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c])
                    else:
                        end = u1 + 1
                    if end <= start:
                        continue
                    last = _prev_union(idxA, idxC, end)       # last union point of the run [start, end)
                    if last < start:
                        start = end
                        continue
                    F = _F_at(last, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c])
                    B = _betainc_c(aa[c], bb[c], _clip01(F), 0)
                    m = B - prevB
                    prevB = B
                    ra0 = _risk_norm(grid, tau, idxA, cwA, cwxA, twA, twxA, start)
                    ra1 = _risk_norm(grid, tau, idxA, cwA, cwxA, twA, twxA, last)
                    ma = ra0 if ra0 < ra1 else ra1
                    if start <= qA and qA <= last and qvA < ma:
                        ma = qvA
                    rc0 = _risk_norm(grid, tau, idxC, cwC, cwxC, twC[c], twxC[c], start)
                    rc1 = _risk_norm(grid, tau, idxC, cwC, cwxC, twC[c], twxC[c], last)
                    mc = rc0 if rc0 < rc1 else rc1
                    if start <= qC[c] and qC[c] <= last and qvC[c] < mc:
                        mc = qvC[c]
                    sa_ += m * ma; sc_ += m * mc
                    # upper: a convex function's largest value over a run is at one of its ends
                    ha_ += m * (ra0 if ra0 > ra1 else ra1); hc_ += m * (rc0 if rc0 > rc1 else rc1)
                    start = end
                sumA[c] = sa_; sumC[c] = sc_; supA[c] = ha_; supC[c] = hc_


    pairs_to_bits = _ref.pairs_to_bits

    rows_to_bits = _ref.rows_to_bits

    symmetrize_bits = _ref.symmetrize_bits

    bit_linkage_roots = _ref.bit_linkage_roots

    equal_value_linkage_roots = _ref.equal_value_linkage_roots

    first_occurrence_mask = _ref.first_occurrence_mask

    @numba.njit(cache=True)
    def _row_find(nbr, s, e, x):
        """Position of ``x`` in the sorted ``nbr[s:e]``, or -1."""
        lo = s; hi = e
        while lo < hi:
            mid = (lo + hi) >> 1
            if nbr[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo if lo < e and nbr[lo] == x else -1

    @numba.njit(cache=True)
    def _heap_less(hv, ha, hb, i, j):
        """Tuple order of (value, a, b), as heapq compares ``(value, a, b)``."""
        if hv[i] != hv[j]:
            return hv[i] < hv[j]
        if ha[i] != ha[j]:
            return ha[i] < ha[j]
        return hb[i] < hb[j]

    @numba.njit(cache=True)
    def _heap_swap(hv, ha, hb, i, j):
        hv[i], hv[j] = hv[j], hv[i]
        ha[i], ha[j] = ha[j], ha[i]
        hb[i], hb[j] = hb[j], hb[i]

    @numba.njit(cache=True)
    def _sift_down(hv, ha, hb, size, i):
        while True:
            l = 2 * i + 1
            if l >= size:
                return
            m = l
            r = l + 1
            if r < size and _heap_less(hv, ha, hb, r, l):
                m = r
            if _heap_less(hv, ha, hb, m, i):
                _heap_swap(hv, ha, hb, m, i)
                i = m
            else:
                return

    @numba.njit(cache=True)
    def _sift_up(hv, ha, hb, i):
        while i > 0:
            p = (i - 1) >> 1
            if _heap_less(hv, ha, hb, i, p):
                _heap_swap(hv, ha, hb, i, p)
                i = p
            else:
                return

    @numba.njit(cache=True)
    def adjacency_rows(n, lo, hi, val):
        """Symmetric adjacency of the pairs as rows sorted by neighbour: (indptr, neighbour, value).
        Returns a negative indptr[0] when a pair occurs twice."""
        deg = np.zeros(n + 1, np.int64)
        for k in range(len(lo)):
            deg[lo[k] + 1] += 1
            deg[hi[k] + 1] += 1
        indptr = np.cumsum(deg)
        cursor = indptr[:-1].copy()
        nbr = np.empty(indptr[-1], np.int32)
        ev = np.empty(indptr[-1], np.float64)
        for k in range(len(lo)):
            a = lo[k]; b = hi[k]
            nbr[cursor[a]] = b; ev[cursor[a]] = val[k]; cursor[a] += 1
            nbr[cursor[b]] = a; ev[cursor[b]] = val[k]; cursor[b] += 1
        for u in range(n):
            s = indptr[u]; e = indptr[u + 1]
            if e - s > 1:
                order = np.argsort(nbr[s:e], kind="mergesort")
                nbr[s:e] = nbr[s:e][order]
                ev[s:e] = ev[s:e][order]
                for p in range(s + 1, e):
                    if nbr[p] == nbr[p - 1]:
                        indptr[0] = -1
                        return indptr, nbr, ev
        return indptr, nbr, ev

    @numba.njit(cache=True)
    def complete_linkage_parents(n, indptr, nbr, ev, hv, ha, hb, ta, tb, tv):
        """``clustering._sparse_complete_linkage`` on adjacency rows: the same merges in the same order.

        The heap holds (D_CL, a, b) with a < b and pops the smallest tuple, as ``heapq`` does; ``hv, ha,
        hb`` arrive sorted (a valid heap). A popped entry is stale when either pool has merged away or the
        pair's linkage has changed. Merging b into a: for every live neighbour c of a, the linkage becomes
        max(D(a, c), D(b, c)) when c is a neighbour of b, else the pair is no longer admissible (+inf, so
        dropped from both rows); a changed linkage is pushed. A pool's row only ever loses entries, so
        the rows are fixed arrays with dropped entries marked NaN; rows still naming a merged pool are
        skipped by liveness. Returns each task's parent (merged pool -> the pool it merged into) and the
        number of merges; merge m is recorded as (ta[m], tb[m], tv[m]) = (kept pool, merged pool, D_CL).
        """
        size = len(hv)
        alive = np.ones(n, np.bool_)
        parent = np.arange(n)
        merges = 0
        while size > 0:
            v = hv[0]; a = ha[0]; b = hb[0]
            size -= 1
            if size > 0:
                hv[0] = hv[size]; ha[0] = ha[size]; hb[0] = hb[size]
                _sift_down(hv, ha, hb, size, 0)
            if not alive[a] or not alive[b]:
                continue
            p = _row_find(nbr, indptr[a], indptr[a + 1], b)
            if p < 0 or np.isnan(ev[p]) or ev[p] != v:
                continue
            for p in range(indptr[a], indptr[a + 1]):
                c = nbr[p]
                va = ev[p]
                if c == b or np.isnan(va) or not alive[c]:
                    continue
                q = _row_find(nbr, indptr[b], indptr[b + 1], c)
                r = _row_find(nbr, indptr[c], indptr[c + 1], a)
                if q < 0 or np.isnan(ev[q]):
                    ev[p] = np.nan; ev[r] = np.nan
                    continue
                vb = ev[q]
                linkage = vb if vb > va else va
                ev[p] = linkage; ev[r] = linkage
                if linkage != va:
                    if size == len(hv):
                        grow = max(16, len(hv))
                        hv2 = np.empty(len(hv) + grow, hv.dtype); hv2[:size] = hv[:size]; hv = hv2
                        ha2 = np.empty(len(ha) + grow, ha.dtype); ha2[:size] = ha[:size]; ha = ha2
                        hb2 = np.empty(len(hb) + grow, hb.dtype); hb2[:size] = hb[:size]; hb = hb2
                    hv[size] = linkage; ha[size] = min(a, c); hb[size] = max(a, c)
                    _sift_up(hv, ha, hb, size)
                    size += 1
            alive[b] = False
            parent[b] = a
            ta[merges] = a; tb[merges] = b; tv[merges] = v
            merges += 1
        return parent, merges

    @numba.njit(cache=True)
    def pair_distance(a, b, prof, traj, tlen, tfin, stages, sp, sc, ss, threshold, limit):
        """``D_task(a, b)`` as ``SparseTaskGeometry._scaled_distances`` of the raw block computes it:
        euclidean distances summed in index order (scipy's cdist), the curve over the common trajectory
        length divided by its square root, each component divided by its scale, squared, the squares added
        first to last, square root.

        Lower-bound pruning: D >= B = sqrt((p/sp)^2 + (s/ss)^2) exactly (adding a non-negative term never
        rounds a sum down). When B > ``threshold`` and B >= ``limit`` the caller only needs to know
        D > threshold and D >= limit, so +inf is returned without the curve. Not when the curve could be
        NaN (a non-finite trajectory value within the common length), where D is NaN, not large.
        """
        sq = 0.0
        for k in range(prof.shape[1]):
            d = prof[a, k] - prof[b, k]
            sq += d * d
        p = np.sqrt(sq) / sp
        s = abs(stages[a] - stages[b]) / ss
        L = min(tlen[a], tlen[b])
        if tfin[a] >= L and tfin[b] >= L:
            bound = np.sqrt(p * p + s * s)
            if bound > threshold and bound >= limit:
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
    def pair_distances(u, v, prof, traj, tlen, tfin, stages, sp, sc, ss, threshold, limit):
        """``pair_distance(u[i], v[i], ..., threshold, limit[i])`` for every i."""
        out = np.empty(len(u))
        for i in range(len(u)):
            out[i] = pair_distance(u[i], v[i], prof, traj, tlen, tfin, stages, sp, sc, ss, threshold, limit[i])
        return out

    @numba.njit(cache=True)
    def repeated_sums(k, c, a, b):
        """Per point: 0.0 plus ``a`` added ``k`` times, then ``b`` added ``c`` times, one addition at a
        time -- what ``np.bincount`` accumulates for ``k`` inputs of weight ``a`` followed by ``c`` of
        weight ``b`` at that point."""
        out = np.empty(len(k))
        for i in range(len(k)):
            s = 0.0
            for _ in range(k[i]):
                s += a
            for _ in range(c[i]):
                s += b
            out[i] = s
        return out
else:
    HAVE_C_BETAINC = False

_SCRATCH = _ref._SCRATCH


_fused_available = _ref._fused_available


_scratch = _ref._scratch


_scipy_betainc = _ref._scipy_betainc


_viewable = _ref._viewable


_addresses = _ref._addresses


delta_batch_sparse = _ref.delta_batch_sparse


#: Window runs per bound in ``delta_bounds_table`` (each costs one betainc).
BOUND_SEGMENTS = 8


def _bound_record(model, st, tau, exact_own_risk, own_quantile):
    """A sparse state's fixed inputs to the bound, cached in the state: integers (n, support length,
    tau-quantile index, three array addresses) and floats (total weight, total weighted value, risk at the
    tau-quantile, own risk); None when its arrays cannot be read in place."""
    key = ("bound", tau)
    rec = st[5].get(key)
    if rec is None:
        if not _viewable(st):
            rec = st[5][key] = (None, None)
        else:
            q, qv = own_quantile(st, tau)
            a0, a1, a2 = _addresses(st)
            rec = st[5][key] = ((st[0], len(st[1]), q, a0, a1, a2),
                                (st[3][-1], st[4][-1], qv, exact_own_risk(model, st, tau)))
    return rec



class StateTable:
    """Per-quantile bound inputs of every pool state, indexed by pool id (ids only grow), written once
    when the state is created: size, total weight and weighted value, tau-quantile index and its risk,
    own risk, the three array addresses and the support length (``_bound_record``'s values)."""

    def __init__(self, model, tau, exact_own_risk, own_quantile, capacity=1024):
        self.model, self.tau, self.own, self.quantile = model, tau, exact_own_risk, own_quantile
        self.ints = np.zeros((capacity, 6), np.int64)      # n, length, q, addr0, addr1, addr2
        self.flts = np.zeros((capacity, 4))                # tw, twx, qv, own
        self.ok = np.zeros(capacity, np.bool_)             # readable in place
        self.levels = np.full((1024, 2), np.nan)          # pool size -> order-statistic CDF levels

    def add(self, pid, st):
        if pid >= len(self.ok):
            grow = max(pid + 1, 2 * len(self.ok))
            self.ints = np.resize(self.ints, (grow, 6)); self.flts = np.resize(self.flts, (grow, 4))
            ok = np.zeros(grow, np.bool_); ok[:len(self.ok)] = self.ok; self.ok = ok
        if st[0] == 0 or len(st[1]) == 0:     # an empty pool: no bound (scored exactly)
            self.ok[pid] = False
            return
        ints, flts = _bound_record(self.model, st, self.tau, self.own, self.quantile)
        if ints is None:
            self.ok[pid] = False
            return
        self.ints[pid] = ints; self.flts[pid] = flts; self.ok[pid] = True

    def cdf_levels(self, n):
        """model._bounds(k, n - k + 1) for every size in n, from a per-size array filled on first use."""
        top = int(n.max())
        if top >= len(self.levels):
            grow = max(top + 1, 2 * len(self.levels))
            lv = np.full((grow, 2), np.nan); lv[:len(self.levels)] = self.levels; self.levels = lv
        out = self.levels[n]
        missing = np.isnan(out[:, 0])
        if missing.any():
            tau = self.tau
            for m in np.unique(n[missing]).tolist():
                k = max(int(np.ceil(m * tau - 1e-9)), 1)
                self.levels[m] = self.model._bounds(int(k), int(m - k + 1))
            out = self.levels[n]
        return out


def delta_bounds_table(model, table, a, sa, cands):
    """Lower and upper bounds of ``Delta_tau(A, C)`` for pool ``a`` (state ``sa``) against the pools ``cands``
    (their bound inputs read from ``table``), with the rounding margin of each; None when the fused
    kernel's conditions do not hold (then nothing is pruned).

    ``Delta = pa (R_A(AuC) - R_A(A)) + pb (R_C(AuC) - R_C(C))``, where ``R_P(AuC)`` is the window sum of
    ``_delta_fused``; each is bounded below by ``_delta_bound_sums_bs``. A candidate whose record is not
    readable gets (-inf, +inf).
    """
    if not (AVAILABLE and HAVE_C_BETAINC and _fused_available()) or not len(cands) \
            or sa[0] == 0 or model._betainc is not _scipy_betainc() or not table.ok[a]:
        return None
    usable = table.ok[cands]
    if not usable.all():
        out = delta_bounds_table(model, table, a, sa, cands[usable]) if usable.any() else None
        lb = np.full(len(cands), -np.inf); ub = np.full(len(cands), np.inf); margin = np.zeros(len(cands))
        if out is not None:
            lb[usable], ub[usable], margin[usable] = out
        return lb, ub, margin
    ci, cf = table.ints[cands], table.flts[cands]
    nb = ci[:, 0]
    nA, _, qA, _, _, _ = table.ints[a]
    twA, twxA, qvA, ownA = table.flts[a]
    n = nA + nb
    pa = nA / n; pb = nb / n
    twC, twxC, qvC, ownC = cf[:, 0], cf[:, 1], cf[:, 2], cf[:, 3]
    denom = pa * twA + pb * twC
    k = np.maximum(np.ceil(n * table.tau - 1e-9).astype(np.int64), 1)
    bounds = table.cdf_levels(n)
    if not (np.all(np.isfinite(denom) & (denom > 0)) and np.all(np.isfinite(bounds))):
        return None
    m = len(cands)
    sumA = np.zeros(m); sumC = np.zeros(m); supA = np.zeros(m); supC = np.zeros(m)
    _delta_bound_sums_bs(model.grid, float(table.tau), np.asarray(sa[1], np.int64), sa[3], sa[4], twA, twxA,
                         np.ascontiguousarray(ci[:, 3]), np.ascontiguousarray(ci[:, 4]), np.ascontiguousarray(ci[:, 5]),
                         np.ascontiguousarray(ci[:, 1]), pa, pb, denom, np.ascontiguousarray(bounds[:, 0]),
                         np.ascontiguousarray(bounds[:, 1]), k.astype(float), (n - k + 1).astype(float), twC, twxC,
                         int(qA), float(qvA), np.ascontiguousarray(ci[:, 2]), qvC, int(BOUND_SEGMENTS),
                         np.ones(m, np.bool_), sumA, sumC, supA, supC)
    lb = pa * (sumA - ownA) + pb * (sumC - ownC)
    ub = pa * (supA - ownA) + pb * (supC - ownC)
    margin = 1e-9 * (pa * (np.abs(supA) + abs(ownA)) + pb * (np.abs(supC) + np.abs(ownC)))
    return lb, ub, margin
