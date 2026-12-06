"""Optional compiled kernels for BV-Pinball-Q merge scoring (numba).

``delta_batch_sparse(model, sa, scs, tau)`` returns exactly what ``bv_pinball._exact_delta_batch_numpy``
returns for the sparse representation: every value goes through the same floating-point operations in
the same order (merged CDF, window, order-statistic masses from scipy's ``betainc``, risk terms), and
each candidate's two risk sums replicate ``ndarray.sum()``: numpy's pairwise summation within
buffer-sized chunks (``np.getbufsize()`` elements), the chunk sums added in order. numba is an
optional dependency: without it, or with ``AUTODELPHIRF_NUMBA=0``, the pure-numpy path is used.
"""
from __future__ import annotations

import os

import numpy as np

try:  # optional
    if os.environ.get("AUTODELPHIRF_NUMBA", "1") == "0":
        raise ImportError("disabled by AUTODELPHIRF_NUMBA=0")
    import numba
    AVAILABLE = True
except Exception:  # pragma: no cover - not installed, disabled, or an install that fails to load
    numba = None
    AVAILABLE = False


if AVAILABLE:
    @numba.njit(cache=True)
    def _pairwise(a, lo, n):
        """numpy's pairwise sum of a[lo:lo+n] (blocks of 8 up to 128, then halves)."""
        if n < 8:
            res = -0.0
            for i in range(n):
                res += a[lo + i]
            return res
        elif n <= 128:
            r0 = a[lo]; r1 = a[lo + 1]; r2 = a[lo + 2]; r3 = a[lo + 3]
            r4 = a[lo + 4]; r5 = a[lo + 5]; r6 = a[lo + 6]; r7 = a[lo + 7]
            i = 8
            while i < n - (n % 8):
                r0 += a[lo + i]; r1 += a[lo + i + 1]; r2 += a[lo + i + 2]; r3 += a[lo + i + 3]
                r4 += a[lo + i + 4]; r5 += a[lo + i + 5]; r6 += a[lo + i + 6]; r7 += a[lo + i + 7]
                i += 8
            res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
            while i < n:
                res += a[lo + i]
                i += 1
            return res
        n2 = n // 2
        n2 -= n2 % 8
        return _pairwise(a, lo, n2) + _pairwise(a, lo + n2, n - n2)

    @numba.njit(cache=True)
    def _numpy_sum(a, lo, n, bufsize):
        """``a[lo:lo+n].sum()`` as numpy computes it: pairwise per chunk of ``bufsize``, chunks in order."""
        res = 0.0
        s = 0
        while s < n:
            m = min(bufsize, n - s)
            res += _pairwise(a, lo + s, m)
            s += m
        return res

    from numba.core import cgutils as _cgutils
    from numba.extending import intrinsic as _intrinsic

    @_intrinsic
    def _as_voidptr(typingctx, src):
        """An integer address as a void pointer (to view a state's array in place, without a copy)."""
        sig = numba.types.voidptr(src)

        def codegen(context, builder, signature, args):
            return builder.inttoptr(args[0], _cgutils.voidptr_t)
        return sig, codegen

    @numba.njit(cache=True)
    def _view_i64(addr, n):
        return numba.carray(_as_voidptr(addr), n, np.int64)

    @numba.njit(cache=True)
    def _view_f64(addr, n):
        return numba.carray(_as_voidptr(addr), n, np.float64)

    @numba.njit(cache=True)
    def _running_at(idx, cw, cwx, j):
        """``_running``: the running sums at the last support point <= j (0 before the first)."""
        p = np.searchsorted(idx, j, side="right") - 1
        if p < 0:
            return 0.0, 0.0
        return cw[p], cwx[p]

    @numba.njit(cache=True)
    def _windows(idxA, cwA, offs, idxC, cwC, pa, pb, denom, lo_b, hi_b, out_cols, out_F, out_cand, Fprev):
        """Per candidate: union support, merged CDF, window [p0, p1]; window points written in order."""
        m = len(pa)
        pos = 0
        nA = len(idxA)
        for c in range(m):
            s0 = offs[c]; s1 = offs[c + 1]
            # union of idxA and idxC[s0:s1] (both sorted, unique)
            ia = 0; ic = s0
            nU = 0
            # first pass: union values into a scratch region of out_cols starting at pos (overwritten below)
            ulen = nA + (s1 - s0)
            U = np.empty(ulen, np.int64)
            while ia < nA or ic < s1:
                if ic >= s1 or (ia < nA and idxA[ia] < idxC[ic]):
                    U[nU] = idxA[ia]; ia += 1
                elif ia >= nA or idxC[ic] < idxA[ia]:
                    U[nU] = idxC[ic]; ic += 1
                else:
                    U[nU] = idxA[ia]; ia += 1; ic += 1
                nU += 1
            F = np.empty(nU)
            pA = -1; pC = s0 - 1
            for i in range(nU):
                u = U[i]
                while pA + 1 < nA and idxA[pA + 1] <= u:
                    pA += 1
                while pC + 1 < s1 and idxC[pC + 1] <= u:
                    pC += 1
                wa = cwA[pA] if pA >= 0 else 0.0
                wc = cwC[pC] if pC >= s0 else 0.0
                F[i] = (pa[c] * wa + pb[c] * wc) / denom[c]
            p0 = nU
            for i in range(nU):
                if F[i] >= lo_b[c]:
                    p0 = i
                    break
            p1 = nU - 1
            for i in range(nU):
                if F[i] >= hi_b[c]:
                    p1 = i
                    break
            Fprev[c] = F[p0 - 1] if (p0 > 0 and p0 <= nU) else 0.0
            for i in range(p0, p1 + 1):
                out_cols[pos] = U[i]; out_F[pos] = F[i]; out_cand[pos] = c
                pos += 1
        return pos

    @numba.njit(cache=True)
    def _F_at(u, idxA, cwA, idxC, cwC, s0, s1, pa, pb, denom):
        """The merged CDF at grid index u, as ``_windows`` computes it at a union point."""
        pA = np.searchsorted(idxA, u, side="right") - 1
        pC = s0 + np.searchsorted(idxC[s0:s1], u, side="right") - 1
        wa = cwA[pA] if pA >= 0 else 0.0
        wc = cwC[pC] if pC >= s0 else 0.0
        return (pa * wa + pb * wc) / denom

    @numba.njit(cache=True)
    def _first_reaching(level, lo_u, hi_u, idxA, cwA, idxC, cwC, s0, s1, pa, pb, denom):
        """Smallest grid index u in [lo_u, hi_u] with F(u) >= level (hi_u + 1 when none).

        F is a non-decreasing step function of u that only rises at union points, so the smallest
        such u at or after the first union point is itself a union point."""
        a = lo_u; b = hi_u + 1
        while a < b:
            mid = (a + b) // 2
            if _F_at(mid, idxA, cwA, idxC, cwC, s0, s1, pa, pb, denom) >= level:
                b = mid
            else:
                a = mid + 1
        return a

    @numba.njit(cache=True)
    def _window_one(idxA, cwA, idxC, cwC, s0, s1, pa, pb, denom, lo, hi, out_cols, out_F, out_cand, Fprev, c, pos):
        """One candidate (its support idxC[s0:s1]): window ends by binary search on the monotone merged CDF,
        then the union points inside the window with their F, written from ``pos``; returns the new end."""
        nA = len(idxA)
        if nA == 0 and s1 == s0:
            Fprev[c] = 0.0
            return pos
        umin = idxA[0] if nA else idxC[s0]
        if s1 > s0 and idxC[s0] < umin:
            umin = idxC[s0]
        umax = idxA[nA - 1] if nA else idxC[s1 - 1]
        if s1 > s0 and idxC[s1 - 1] > umax:
            umax = idxC[s1 - 1]
        u0 = _first_reaching(lo, umin, umax, idxA, cwA, idxC, cwC, s0, s1, pa, pb, denom)
        u1 = _first_reaching(hi, umin, umax, idxA, cwA, idxC, cwC, s0, s1, pa, pb, denom)
        if u1 > umax:
            u1 = umax
        # Fprev: F at the union point before the first window point (before the end when none).
        ref = u0 if u0 <= umax else umax + 1
        ia = np.searchsorted(idxA, ref, side="left")
        ic = s0 + np.searchsorted(idxC[s0:s1], ref, side="left")
        prev = -1
        if ia > 0:
            prev = idxA[ia - 1]
        if ic > s0 and idxC[ic - 1] > prev:
            prev = idxC[ic - 1]
        Fprev[c] = _F_at(prev, idxA, cwA, idxC, cwC, s0, s1, pa, pb, denom) if prev >= 0 else 0.0
        if u0 > umax or u1 < u0:
            return pos
        # union points in [u0, u1], with running positions as in _windows
        pA = ia - 1; pC = ic - 1
        while True:
            nxt = -1
            if ia < nA and idxA[ia] <= u1:
                nxt = idxA[ia]
            if ic < s1 and idxC[ic] <= u1 and (nxt < 0 or idxC[ic] < nxt):
                nxt = idxC[ic]
            if nxt < 0:
                break
            if ia < nA and idxA[ia] == nxt:
                pA = ia; ia += 1
            if ic < s1 and idxC[ic] == nxt:
                pC = ic; ic += 1
            wa = cwA[pA] if pA >= 0 else 0.0
            wc = cwC[pC] if pC >= s0 else 0.0
            out_cols[pos] = nxt; out_F[pos] = (pa * wa + pb * wc) / denom; out_cand[pos] = c
            pos += 1
        return pos

    @numba.njit(cache=True)
    def _windows_bsearch(idxA, cwA, offs, idxC, cwC, pa, pb, denom, lo_b, hi_b, out_cols, out_F, out_cand,
                         Fprev):
        """``_windows`` without building the union: the window ends by binary search on the (monotone)
        merged CDF, then only the union points inside the window. Same points, same F values."""
        pos = 0
        for c in range(len(pa)):
            pos = _window_one(idxA, cwA, idxC, cwC, offs[c], offs[c + 1], pa[c], pb[c], denom[c], lo_b[c], hi_b[c],
                              out_cols, out_F, out_cand, Fprev, c, pos)
        return pos

    @numba.njit(cache=True)
    def _risk_sums(grid, tau, idxA, cwA, cwxA, twA, twxA, offs, idxC, cwC, cwxC, twC, twxC,
                   cols, cand, mass, ra, rb, bufsize):
        """Risk terms at the window points and each candidate's two pairwise sums."""
        k = len(cols)
        termA = np.empty(k); termC = np.empty(k)
        for i in range(k):
            c = cand[i]; col = cols[i]
            x = grid[col]
            hp = col > 0
            aw, awx = _running_at(idxA, cwA, cwxA, col - 1)
            s0 = offs[c]; s1 = offs[c + 1]
            p = np.searchsorted(idxC[s0:s1], col - 1, side="right") - 1
            if p >= 0:
                cw_, cwx_ = cwC[s0 + p], cwxC[s0 + p]
            else:
                cw_, cwx_ = 0.0, 0.0
            rA = tau * (twxA - x * twA) - ((awx if hp else 0.0) - x * (aw if hp else 0.0))
            rC = tau * (twxC[c] - x * twC[c]) - ((cwx_ if hp else 0.0) - x * (cw_ if hp else 0.0))
            termA[i] = rA / twA * mass[i]
            termC[i] = rC / twC[c] * mass[i]
        i = 0
        while i < k:
            j = i
            while j < k and cand[j] == cand[i]:
                j += 1
            ra[cand[i]] = _numpy_sum(termA, i, j - i, bufsize)
            rb[cand[i]] = _numpy_sum(termC, i, j - i, bufsize)
            i = j


    @numba.njit(cache=True)
    def _windows_bsearch_views(idxA, cwA, a_idx, a_cw, lens, pa, pb, denom, lo_b, hi_b, out_cols, out_F, out_cand,
                               Fprev):
        """``_windows_bsearch`` reading each candidate's arrays in place (addresses and lengths)."""
        pos = 0
        for c in range(len(pa)):
            idxC = _view_i64(a_idx[c], lens[c]); cwC = _view_f64(a_cw[c], lens[c])
            pos = _window_one(idxA, cwA, idxC, cwC, 0, lens[c], pa[c], pb[c], denom[c], lo_b[c], hi_b[c],
                              out_cols, out_F, out_cand, Fprev, c, pos)
        return pos

    @numba.njit(cache=True)
    def _risk_sums_views(grid, tau, idxA, cwA, cwxA, twA, twxA, a_idx, a_cw, a_cwx, lens, twC, twxC,
                         cols, cand, mass, ra, rb, bufsize):
        """``_risk_sums`` reading each candidate's arrays in place (same operations, same order)."""
        k = len(cols)
        termA = np.empty(k); termC = np.empty(k)
        i = 0
        while i < k:
            c = cand[i]
            idxC = _view_i64(a_idx[c], lens[c]); cwC = _view_f64(a_cw[c], lens[c]); cwxC = _view_f64(a_cwx[c], lens[c])
            while i < k and cand[i] == c:
                col = cols[i]
                x = grid[col]
                hp = col > 0
                aw, awx = _running_at(idxA, cwA, cwxA, col - 1)
                p = np.searchsorted(idxC, col - 1, side="right") - 1
                if p >= 0:
                    cw_, cwx_ = cwC[p], cwxC[p]
                else:
                    cw_, cwx_ = 0.0, 0.0
                rA = tau * (twxA - x * twA) - ((awx if hp else 0.0) - x * (aw if hp else 0.0))
                rC = tau * (twxC[c] - x * twC[c]) - ((cwx_ if hp else 0.0) - x * (cw_ if hp else 0.0))
                termA[i] = rA / twA * mass[i]
                termC[i] = rC / twC[c] * mass[i]
                i += 1
        i = 0
        while i < k:
            j = i
            while j < k and cand[j] == cand[i]:
                j += 1
            ra[cand[i]] = _numpy_sum(termA, i, j - i, bufsize)
            rb[cand[i]] = _numpy_sum(termC, i, j - i, bufsize)
            i = j

    # scipy's compiled betainc (the function behind the scipy.special.betainc ufunc), callable from numba.
    try:
        import ctypes as _ctypes
        from numba.extending import get_cython_function_address as _cython_address
        _betainc_c = _ctypes.CFUNCTYPE(_ctypes.c_double, _ctypes.c_double, _ctypes.c_double, _ctypes.c_double,
                                       _ctypes.c_int)(_cython_address("scipy.special.cython_special",
                                                                      "__pyx_fuse_0betainc"))
        HAVE_C_BETAINC = True
    except Exception:  # pragma: no cover - a scipy without the exported function
        HAVE_C_BETAINC = False

    if HAVE_C_BETAINC:
        @numba.njit(cache=False)  # calls scipy through a function pointer: not cacheable on disk
        def _betainc_many(a, b, x, out):
            for i in range(len(x)):
                out[i] = _betainc_c(a[i], b[i], x[i], 0)

        @numba.njit(cache=True)
        def _clip01(x):
            """np.clip(x, 0, 1) for one value (NaN stays NaN)."""
            if x < 0.0:
                return 0.0
            if x > 1.0:
                return 1.0
            return x

        @numba.njit(cache=False)  # calls scipy through a function pointer: not cacheable on disk
        def _delta_fused(grid, tau, idxA, cwA, cwxA, twA, twxA, a_idx, a_cw, a_cwx, lens, pa, pb, denom, lo_b, hi_b,
                         aa, bb, twC, twxC, termA, termC, ra, rb, bufsize):
            """Per candidate, in one pass and without per-batch arrays: the window by binary search, the
            merged CDF, the order-statistic masses (scipy's betainc), the risk terms at the window points
            and their two sums. The same operations in the same order as the array path."""
            nA = len(idxA)
            for c in range(len(pa)):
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
                    continue  # empty window: both sums are 0
                u1 = _first_reaching(hi_b[c], umin, umax, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c])
                if u1 > umax:
                    u1 = umax
                if u1 < u0:
                    continue
                ia = np.searchsorted(idxA, u0, side="left")
                ic = np.searchsorted(idxC, u0, side="left")
                prev = -1
                if ia > 0:
                    prev = idxA[ia - 1]
                if ic > 0 and idxC[ic - 1] > prev:
                    prev = idxC[ic - 1]
                Fprev = _F_at(prev, idxA, cwA, idxC, cwC, 0, s1, pa[c], pb[c], denom[c]) if prev >= 0 else 0.0
                prevB = _betainc_c(aa[c], bb[c], _clip01(Fprev), 0)
                pA = ia - 1; pC = ic - 1
                k = 0
                while True:
                    nxt = -1
                    if ia < nA and idxA[ia] <= u1:
                        nxt = idxA[ia]
                    if ic < s1 and idxC[ic] <= u1 and (nxt < 0 or idxC[ic] < nxt):
                        nxt = idxC[ic]
                    if nxt < 0:
                        break
                    # running sums at nxt - 1 (the last support points before nxt), as _running_at gives
                    aw = cwA[pA] if pA >= 0 else 0.0
                    awx = cwxA[pA] if pA >= 0 else 0.0
                    cw_ = cwC[pC] if pC >= 0 else 0.0
                    cwx_ = cwxC[pC] if pC >= 0 else 0.0
                    if ia < nA and idxA[ia] == nxt:
                        pA = ia; ia += 1
                    if ic < s1 and idxC[ic] == nxt:
                        pC = ic; ic += 1
                    wa = cwA[pA] if pA >= 0 else 0.0
                    wc = cwC[pC] if pC >= 0 else 0.0
                    F = (pa[c] * wa + pb[c] * wc) / denom[c]
                    B = _betainc_c(aa[c], bb[c], _clip01(F), 0)
                    mass = B - prevB
                    prevB = B
                    x = grid[nxt]
                    hp = nxt > 0
                    rA = tau * (twxA - x * twA) - ((awx if hp else 0.0) - x * (aw if hp else 0.0))
                    rC = tau * (twxC[c] - x * twC[c]) - ((cwx_ if hp else 0.0) - x * (cw_ if hp else 0.0))
                    termA[k] = rA / twA * mass
                    termC[k] = rC / twC[c] * mass
                    k += 1
                ra[c] = _numpy_sum(termA, 0, k, bufsize)
                rb[c] = _numpy_sum(termC, 0, k, bufsize)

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

    @numba.njit(cache=True)
    def pair_cache_lookup(index, keys, out):
        """Slot of every key in the pair cache (-1 when absent)."""
        for i in range(len(keys)):
            out[i] = index.get(keys[i], -1)

    @numba.njit(cache=True)
    def pair_cache_insert(index, partners, free, n_free, next_slot, keys, a, cands, out):
        """Give every key a slot (freed slots first), record it under both pools for deletion; returns
        (free slots left, next new slot)."""
        for i in range(len(keys)):
            if n_free > 0:
                n_free -= 1
                slot = free[n_free]
            else:
                slot = next_slot
                next_slot += 1
            index[keys[i]] = slot
            out[i] = slot
            for pool in (a, cands[i]):
                if pool not in partners:
                    partners[pool] = numba.typed.List.empty_list(numba.int64)
                partners[pool].append(keys[i])
        return n_free, next_slot

    @numba.njit(cache=True)
    def pair_cache_retire(index, partners, free, n_free, pool):
        """Drop every cached pair of a merged pool (its id is never used again); returns the free count."""
        if pool in partners:
            for key in partners.pop(pool):
                slot = index.pop(key, -1)
                if slot >= 0:
                    free[n_free] = slot
                    n_free += 1
        return n_free

    @numba.njit(cache=True)
    def pairs_to_bits(n, pi, pj):
        """Symmetric adjacency bit matrix (n x ceil(n/64) words) of the pairs (pi, pj)."""
        words = (n + 63) >> 6
        bits = np.zeros((n, words), np.uint64)
        one = np.uint64(1)
        for k in range(len(pi)):
            i = pi[k]; j = pj[k]
            bits[i, j >> 6] |= one << np.uint64(j & 63)
            bits[j, i >> 6] |= one << np.uint64(i & 63)
        return bits

    @numba.njit(cache=True)
    def rows_to_bits(nrows, words, rows, cols):
        """Bit rows (nrows x words) with bit cols[k] set in row rows[k] (one lag's searched pairs)."""
        bits = np.zeros((nrows, words), np.uint64)
        one = np.uint64(1)
        for k in range(len(rows)):
            j = cols[k]
            bits[rows[k], j >> 6] |= one << np.uint64(j & 63)
        return bits

    @numba.njit(cache=True)
    def symmetrize_bits(bits):
        """bits |= bits transposed, in place; the diagonal cleared."""
        n = bits.shape[0]
        one = np.uint64(1)
        for i in range(n):
            for w in range(bits.shape[1]):
                word = bits[i, w]
                while word != 0:
                    low = word & (~word + one)
                    b = 0
                    t = low
                    while t > one:
                        t >>= one
                        b += 1
                    j = (w << 6) + b
                    bits[j, i >> 6] |= one << np.uint64(i & 63)
                    word &= ~low
        for i in range(n):
            bits[i, i >> 6] &= ~(one << np.uint64(i & 63))

    @numba.njit(cache=True)
    def bit_linkage_roots(bits):
        """``clustering._equal_value_complete_linkage`` on a symmetric adjacency bit matrix: the pool (its
        smallest task) of every task. Same order of absorption: pools in increasing id, each absorbing the
        smallest surviving larger task admissible to all its members, then intersecting with that task's row."""
        n = bits.shape[0]
        words = bits.shape[1]
        one = np.uint64(1)
        alive = np.ones(n, np.bool_)
        root = np.arange(n)
        common = np.empty(words, np.uint64)
        for i in range(n):
            if not alive[i]:
                continue
            for w in range(words):
                common[w] = bits[i, w]
            last = i
            while True:
                j = -1
                start = last + 1
                w = start >> 6
                while w < words and j < 0:
                    word = common[w]
                    if w == (start >> 6):
                        word &= ~((one << np.uint64(start & 63)) - one)
                    while word != 0:
                        low = word & (~word + one)
                        b = 0
                        t = low
                        while t > one:
                            t >>= one
                            b += 1
                        cand = (w << 6) + b
                        if cand < n and alive[cand]:
                            j = cand
                            break
                        word &= ~low
                    w += 1
                if j < 0:
                    break
                root[j] = i
                alive[j] = False
                for w in range(words):
                    common[w] &= bits[j, w]
                last = j
        return root

    def equal_value_linkage_roots(n, pi, pj):
        """The pool (smallest task) of every task, from admissible pairs (pi, pj), via the bit matrix."""
        return bit_linkage_roots(pairs_to_bits(n, pi, pj))

    @numba.njit(cache=True)
    def first_occurrence_mask(n, lo, hi):
        """True at the first occurrence of each pair (lo, hi) with lo <= hi < n, in input order: the rows
        that ``np.unique(lo * n + hi, return_index=True)`` selects. A bit per (lo, hi) on the full matrix."""
        words = (n + 63) >> 6
        seen = np.zeros((n, words), np.uint64)
        one = np.uint64(1)
        keep = np.zeros(len(lo), np.bool_)
        for k in range(len(lo)):
            i = lo[k]; j = hi[k]
            w = j >> 6; b = one << np.uint64(j & 63)
            if seen[i, w] & b == 0:
                seen[i, w] |= b
                keep[k] = True
        return keep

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
    def pair_distances(u, v, prof, traj, tlen, tfin, stages, sp, sc, ss, threshold, limit):
        """``D_task(u[i], v[i])`` as ``SparseTaskGeometry._scaled_distances`` of the raw block computes it:
        euclidean distances summed in index order (scipy's cdist), the curve over the common trajectory
        length divided by its square root, each component divided by its scale, squared, the squares added
        first to last, square root.

        Lower-bound pruning: D >= B = sqrt((p/sp)^2 + (s/ss)^2) exactly (adding a non-negative term never
        rounds a sum down). When B > ``threshold`` and B >= ``limit[i]`` the caller only needs to know
        D > threshold and D >= limit[i], so +inf is returned without the curve. Not when the curve could
        be NaN (a non-finite trajectory value within the common length), where D is NaN, not large.
        """
        out = np.empty(len(u))
        dp = prof.shape[1]
        for i in range(len(u)):
            a = u[i]; b = v[i]
            sq = 0.0
            for k in range(dp):
                d = prof[a, k] - prof[b, k]
                sq += d * d
            p = np.sqrt(sq) / sp
            s = abs(stages[a] - stages[b]) / ss
            L = min(tlen[a], tlen[b])
            if tfin[a] >= L and tfin[b] >= L:
                bound = np.sqrt(p * p + s * s)
                if bound > threshold and bound >= limit[i]:
                    out[i] = np.inf
                    continue
            if L:
                sq = 0.0
                for k in range(L):
                    d = traj[a, k] - traj[b, k]
                    sq += d * d
                c = np.sqrt(sq) / np.sqrt(np.float64(L)) / sc
            else:
                c = 0.0 / sc
            out[i] = np.sqrt(p * p + c * c + s * s)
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

#: Find each candidate's window by binary search instead of building the union of supports (same values).
BSEARCH_WINDOWS = True
#: Read candidates' arrays in place by address instead of concatenating them per batch (same values).
IN_PLACE = True
#: One compiled pass per candidate (window, masses via scipy's compiled betainc, risk terms, sums), with a
#: reused scratch buffer instead of per-batch arrays; used only after the betainc self-check passes.
FUSED = True
_FUSED_OK = None        # result of the one-time betainc self-check (per process)
_SCRATCH = [np.empty(0), np.empty(0)]


def _fused_available():
    """scipy's compiled betainc gives the ufunc's values bit for bit on a fixed sample (checked once)."""
    global _FUSED_OK
    if _FUSED_OK is None:
        _FUSED_OK = False
        if AVAILABLE and HAVE_C_BETAINC:
            from scipy.special import betainc
            rng = np.random.default_rng(20261203)
            m = 20000
            a = rng.integers(1, 20000, m).astype(float); b = rng.integers(1, 20000, m).astype(float)
            x = np.concatenate([rng.random(m // 2), np.clip(a[m // 2:] / (a[m // 2:] + b[m // 2:])
                                                         + rng.normal(0, 0.01, m - m // 2), 0, 1)])
            x[:4] = [0.0, 1.0, 0.0, 1.0]
            out = np.empty(m)
            _betainc_many(a, b, x, out)
            _FUSED_OK = out.tobytes() == betainc(a, b, x).tobytes()
    return _FUSED_OK


def _scratch(size):
    """Two reusable float buffers of at least ``size`` elements (grown geometrically, per process)."""
    if len(_SCRATCH[0]) < size:
        n = max(int(size), 2 * len(_SCRATCH[0]), 1024)
        _SCRATCH[0] = np.empty(n); _SCRATCH[1] = np.empty(n)
    return _SCRATCH[0], _SCRATCH[1]


def _scipy_betainc():
    from scipy.special import betainc
    return betainc


def _viewable(st):
    """A sparse state whose support and running sums can be read in place (contiguous int64 / float64)."""
    i, cw, cwx = st[1], st[3], st[4]
    return (i.dtype == np.int64 and cw.dtype == np.float64 and cwx.dtype == np.float64
            and i.flags.c_contiguous and cw.flags.c_contiguous and cwx.flags.c_contiguous)


def _addresses(st):
    """Data addresses of a state's support and running sums, cached in the state's dict. The state
    keeps the arrays alive, and states are never modified after they are built."""
    d = st[5]
    a = d.get("_addr")
    if a is None:
        a = d["_addr"] = (st[1].ctypes.data, st[3].ctypes.data, st[4].ctypes.data)
    return a


def delta_batch_sparse(model, sa, scs, tau, exact_own_risk):
    """``_exact_delta_batch_numpy`` for sparse states, with the compiled kernels (same values)."""
    out = np.zeros(len(scs))
    if sa[0] == 0:
        return out
    idx = [c for c, s_ in enumerate(scs) if s_[0] != 0]
    if not idx:
        return out
    nA = sa[0]
    nb = np.array([scs[c][0] for c in idx], np.int64); n = nA + nb
    pa = nA / n; pb = nb / n
    twA = sa[3][-1]; twxA = sa[4][-1]
    twC = np.array([scs[c][3][-1] for c in idx]); twxC = np.array([scs[c][4][-1] for c in idx])
    denom = pa * twA + pb * twC
    k = np.maximum(np.ceil(n * tau - 1e-9).astype(np.int64), 1); a_ = k; b_ = n - k + 1
    bounds = np.array([model._bounds(int(x), int(y)) for x, y in zip(a_, b_)])
    lens = np.array([len(scs[c][1]) for c in idx], np.int64)
    idxA = np.asarray(sa[1], np.int64)
    # Binary search needs a monotone merged CDF: positive finite denominators and finite bounds
    # (always so for pools with rows); otherwise the full union is built.
    monotone = bool(np.all(np.isfinite(denom) & (denom > 0)) and np.all(np.isfinite(bounds)))
    views = monotone and BSEARCH_WINDOWS and IN_PLACE and all(_viewable(scs[c]) for c in idx)
    if views and FUSED and _fused_available() and model._betainc is _scipy_betainc():
        addr = np.array([_addresses(scs[c]) for c in idx], np.int64).reshape(-1, 3)
        termA, termC = _scratch(len(idxA) + int(lens.max()))
        ra = np.zeros(len(idx)); rb = np.zeros(len(idx))
        _delta_fused(model.grid, float(tau), idxA, sa[3], sa[4], twA, twxA, addr[:, 0], addr[:, 1], addr[:, 2], lens,
                     pa, pb, denom, bounds[:, 0], bounds[:, 1], a_.astype(float), b_.astype(float), twC, twxC,
                     termA, termC, ra, rb, int(np.getbufsize()))
        ownA = exact_own_risk(model, sa, tau)
        for r, c in enumerate(idx):
            out[c] = pa[r] * (ra[r] - ownA) + pb[r] * (rb[r] - exact_own_risk(model, scs[c], tau))
        return out
    if views:  # candidates' arrays read in place: no per-batch copy of their supports
        addr = np.array([_addresses(scs[c]) for c in idx], np.int64).reshape(-1, 3)
        cap = int(len(idx) * len(idxA) + lens.sum())
    else:
        offs = np.r_[0, np.cumsum(lens)].astype(np.int64)
        idxC = np.concatenate([scs[c][1] for c in idx]).astype(np.int64)
        cwC = np.concatenate([scs[c][3] for c in idx]); cwxC = np.concatenate([scs[c][4] for c in idx])
        cap = int(len(idx) * len(idxA) + len(idxC))
    cols = np.empty(cap, np.int64); Fsel = np.empty(cap); cand = np.empty(cap, np.int64)
    Fprev = np.zeros(len(idx))
    if views:
        used = _windows_bsearch_views(idxA, sa[3], addr[:, 0], addr[:, 1], lens, pa, pb, denom,
                                      bounds[:, 0], bounds[:, 1], cols, Fsel, cand, Fprev)
    else:
        windows = _windows_bsearch if (monotone and BSEARCH_WINDOWS) else _windows
        used = windows(idxA, sa[3], offs, idxC, cwC, pa, pb, denom, bounds[:, 0], bounds[:, 1],
                       cols, Fsel, cand, Fprev)
    cols, Fsel, cand = cols[:used], Fsel[:used], cand[:used]
    Bprev = model._betainc(a_.astype(float), b_.astype(float), np.clip(Fprev, 0, 1))
    B = model._betainc(a_[cand].astype(float), b_[cand].astype(float), np.clip(Fsel, 0, 1))
    first = np.r_[True, cand[1:] != cand[:-1]] if used else np.zeros(0, bool)
    prevB = np.r_[0.0, B[:-1]] if used else np.zeros(0)
    prevB[first] = Bprev[cand[first]]
    mass = B - prevB
    ra = np.zeros(len(idx)); rb = np.zeros(len(idx))
    if views:
        _risk_sums_views(model.grid, float(tau), idxA, sa[3], sa[4], twA, twxA, addr[:, 0], addr[:, 1], addr[:, 2],
                         lens, twC, twxC, cols, cand, mass, ra, rb, int(np.getbufsize()))
    else:
        _risk_sums(model.grid, float(tau), idxA, sa[3], sa[4], twA, twxA, offs, idxC, cwC, cwxC, twC, twxC,
                   cols, cand, mass, ra, rb, int(np.getbufsize()))
    ownA = exact_own_risk(model, sa, tau)
    for r, c in enumerate(idx):
        out[c] = pa[r] * (ra[r] - ownA) + pb[r] * (rb[r] - exact_own_risk(model, scs[c], tau))
    return out


#: Window runs per bound in ``delta_bounds`` (each costs one betainc).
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


def delta_bounds(model, sa, scs, tau, exact_own_risk, own_quantile):
    """Lower and upper bounds of ``Delta_tau(A, C)`` for the candidate states ``scs`` (sparse states,
    compiled scoring available), with the rounding margin of each; None when the fused kernel's
    conditions do not hold (then nothing is pruned).

    ``Delta = pa (R_A(AuC) - R_A(A)) + pb (R_C(AuC) - R_C(C))``, where ``R_P(AuC)`` is the window sum of
    ``_delta_fused``; each is bounded below by ``_delta_bound_sums_bs``. ``own_quantile(state, tau)`` gives a
    state's tau-quantile grid index and its normalized risk there.
    """
    if not (AVAILABLE and HAVE_C_BETAINC and FUSED and _fused_available()) or not scs or sa[0] == 0 \
            or model._betainc is not _scipy_betainc():
        return None
    recA = _bound_record(model, sa, tau, exact_own_risk, own_quantile)
    recs = [_bound_record(model, s, tau, exact_own_risk, own_quantile) for s in scs]
    if recA[0] is None or any(r[0] is None for r in recs):
        return None
    ints = np.array([r[0] for r in recs], np.int64)
    flts = np.array([r[1] for r in recs])
    nb, lens, qC = ints[:, 0], ints[:, 1], ints[:, 2]
    addr = ints[:, 3:6]
    twC, twxC, qvC, ownC = flts[:, 0], flts[:, 1], flts[:, 2], flts[:, 3]
    nA, _, qA, _, _, _ = recA[0]
    twA, twxA, qvA, ownA = recA[1]
    if np.any(nb == 0):
        return None
    n = nA + nb
    pa = nA / n; pb = nb / n
    denom = pa * twA + pb * twC
    k = np.maximum(np.ceil(n * tau - 1e-9).astype(np.int64), 1); a_ = k; b_ = n - k + 1
    bounds = np.array([model._bounds(int(x), int(y)) for x, y in zip(a_, b_)])
    if not (np.all(np.isfinite(denom) & (denom > 0)) and np.all(np.isfinite(bounds))):
        return None
    idxA = np.asarray(sa[1], np.int64)
    k_ = len(scs)
    sumA = np.zeros(k_); sumC = np.zeros(k_); supA = np.zeros(k_); supC = np.zeros(k_)
    _delta_bound_sums_bs(model.grid, float(tau), idxA, sa[3], sa[4], twA, twxA, addr[:, 0], addr[:, 1],
                         addr[:, 2], lens, pa, pb, denom, bounds[:, 0], bounds[:, 1], a_.astype(float),
                         b_.astype(float), twC, twxC, int(qA), float(qvA), qC, qvC, int(BOUND_SEGMENTS),
                         np.ones(k_, np.bool_), sumA, sumC, supA, supC)
    lb = pa * (sumA - ownA) + pb * (sumC - ownC)
    ub = pa * (supA - ownA) + pb * (supC - ownC)
    # The exact Delta and the bounds are each computed with rounding errors of order 1e-15 relative to
    # the risks involved (window sums of a few hundred terms, betainc to ~1e-15): every comparison uses a
    # margin far above that.
    margin = 1e-9 * (pa * (np.abs(supA) + abs(ownA)) + pb * (np.abs(supC) + np.abs(ownC)))
    return lb, ub, margin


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
    """``delta_bounds`` for pool ``a`` (state ``sa``) against pool ids ``cands``, read from ``table``."""
    if not (AVAILABLE and HAVE_C_BETAINC and FUSED and _fused_available()) or not len(cands) \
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
