"""BV-Pinball-Q: quantile-specific bias--variance pooling after RevRoute's similarity stage.

Replaces the fixed minimum pool size (``enforce_minimum_pool_rows``) with one partition per quantile
level. The method uses one similarity structure and one loss:

* Who may share: the structural neighbours ``N_0`` (same lag in other locations, adjacent observed lags
  in the same location) and the stage-1 similarity pools, which are the starting partition.
* Whether and how much to share: the pinball loss.

  - Each task's revision distribution is shrunk toward its neighbours,
    ``F~_u = lambda_u F^_u + (1 - lambda_u) F_u^ref`` with ``lambda_u = n_u / (n_u + kappa)``.
    ``kappa`` is a credibility ratio estimated from the empirical CDFs: integrated within-task Bernoulli
    variance over noise-corrected between-task CDF discrepancy. By the CRPS identity these are the
    quantile-averaged irreducible pinball risk and pinball transfer cost. The two integrals are summed
    over the origins in the training window ``(S - training_days, S]`` and truncated once.
  - At each quantile ``tau``, pools merge greedily while the exact expected pinball-risk change is
    negative. A pool's ``tau``-quantile estimate is modelled as the ``ceil(n tau)``-th order statistic of
    ``n`` draws from its reference, whose law is a regularized incomplete beta function. So the expected
    risk is exact, with no simulation:
    ``Delta = sum_{P in A,B} pi_P [R^_P(A u B) - R^_P(P)]``.

Greedy step: take the smallest unblocked pool (ties: lowest task index); score every pool holding a
structural neighbour of one of its tasks; merge with the lowest negative change (ties: lowest pool label),
then unblock the merged pool and every pool holding a structural neighbour of it; otherwise block.

The code follows the research implementation (``bv-pinball-cdfpooledexact``) operation for operation, so
the pools are bit-identical to it.
"""
from __future__ import annotations

import heapq
import multiprocessing as mp

import numpy as np
import pandas as pd

#: Quantile levels with their own partition.
QUANTILE_LEVELS = (0.01, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.99)


def _lag_neighbours(nbrs):
    """``nbrs`` when it is the implicit lag-group neighbourhood (``clustering.LagNeighbours``)."""
    from .clustering import LagNeighbours
    return nbrs if isinstance(nbrs, LagNeighbours) else None


# ------------------------------------------------------------------------------------- revision targets
def revision_targets(training: pd.DataFrame, target_lag: int, prototypes, *, target_column: str,
                     value_column: str, train_genuine_events_only: bool = True) -> list[np.ndarray]:
    """Each task's remaining revisions ``target - provisional`` on the working scale.

    The case table is built exactly as in ``build_task_geometry``, so ``prototypes.rows`` (positions
    into that table) select each task's training rows.
    """
    key = (id(training), len(training), int(target_lag), target_column, value_column, bool(train_genuine_events_only))
    if getattr(prototypes, "case_key", None) == key and prototypes.case_revisions is not None:
        # The same table, already built by build_task_geometry from this training frame.
        y = prototypes.case_revisions
        return [y[rows] for rows in prototypes.rows]
    cases = training[training.lag < int(target_lag)].copy()
    if train_genuine_events_only and "genuine_event" in cases:
        cases = cases[cases.genuine_event.fillna(False).astype(bool)]
    cases = cases.dropna(subset=[value_column, target_column]).drop_duplicates(
        ["geo_value", "reference_date", "lag"], keep="last").reset_index(drop=True)
    y = (cases[target_column] - cases[value_column]).to_numpy(float)
    return [y[rows] for rows in prototypes.rows]


def round_targets(ys, resolution: float = 0.0):
    """Round every task's revision targets to a common step, for pool selection only.

    The step is ``delta = resolution * (P90 - P10)`` of all targets of the origin, or
    ``resolution * (max - min)`` when the 10th and 90th percentiles coincide. Each target moves to
    ``delta * round(y / delta)``. ``resolution = 0`` (the default) returns ``ys`` unchanged, so
    pooling stays exact.

    The cost of the exact pinball risk and of the credibility integrals grows with the number of
    distinct targets, which for continuous (e.g. smoothed ratio) signals is close to the number of
    rows. Rounding bounds that number by about ``range / delta``. Every target moves by at most
    ``delta / 2``, and the pinball loss is 1-Lipschitz in its argument, so every pool's expected
    risk moves by at most ``delta / 2``. Only merges whose risk change is that close to zero can
    change. DelphiRF still trains on the unrounded data.

    Returns ``(ys, delta)``; ``delta`` is 0 when nothing was rounded.
    """
    resolution = float(resolution)
    if resolution == 0 or not any(len(y) for y in ys):
        return ys, 0.0
    allrows = np.concatenate([y for y in ys if len(y)])
    p10, p90 = np.quantile(allrows, [0.1, 0.9])
    spread = p90 - p10 if p90 > p10 else allrows.max() - allrows.min()
    delta = float(resolution * spread)
    if not delta > 0:
        return ys, 0.0
    return [np.round(y / delta) * delta for y in ys], delta


# ------------------------------------------------------------------------------- credibility kappa
def cdf_credibility(ys, nbrs, block=None, max_cells=500_000, groups=None):
    """Within-task and between-task CDF variability of one origin.

    ``W = int sigma_w^2(y) dy`` with ``sigma_w^2(y)`` the pooled within-task Bernoulli variance of the
    empirical CDFs (tasks with >= 2 rows), and ``H_raw = int H^2_raw(y) dy`` with ``H^2_raw(y)`` the
    inverse-noise-weighted squared difference between each task's empirical CDF and that of its
    neighbours' rows, minus its sampling noise (not truncated per threshold). Integrals are exact for the
    step CDFs over the origin's grid of distinct revision values. The grid is processed in column blocks,
    so memory is bounded by tasks x block; the result does not depend on the block size.

    Estimability (missing is not zero): ``W`` needs within-task degrees of freedom,
    ``sum_{n_u >= 2} (n_u - 1) > 0``; ``H_raw`` needs ``W`` and at least one task with rows and
    neighbour rows (``sum_u w_u > 0``). A component that cannot be estimated is NaN, which
    :func:`pooled_kappa` treats as "no information from this origin".
    Returns ``(kappa, info)`` with ``kappa = W / max(0, H_raw)`` for this origin alone (``inf``,
    full borrowing, when it is not estimable or ``H_raw <= 0``).

    ``groups`` (optional, one label per task, e.g. its lag): when every task's neighbours include
    all other tasks of its group (as RevRoute's structural neighbours include every task at the
    same lag), the neighbours' counts are computed as the group's total minus the task's own row
    plus the remaining neighbours' rows, instead of a sparse product over all neighbour pairs. The
    counts are integers, so the result is identical; without that structure (checked here) the
    sparse product is used.
    """
    from scipy import sparse
    n = np.array([len(y) for y in ys], float)
    allrows = np.concatenate([y for y in ys if len(y)])
    grid = np.unique(allrows)
    G = len(grid); dy = np.diff(grid)
    U = len(ys)
    group_split = None
    lag_neighbours = _lag_neighbours(nbrs)
    if lag_neighbours is not None:
        # N_0 = the other tasks of the group plus the adjacent lags, by construction: the group-split
        # counts directly, without listing the (tasks x locations) same-group pairs. Every count is an
        # integer, so N and the reference counts equal the explicit sums exactly.
        labels_ = lag_neighbours.group
        n_groups = len(lag_neighbours.members)
        adj_rows = np.repeat(np.arange(U), [len(a) for a in lag_neighbours.adjacent])
        adj_cols = (np.concatenate(lag_neighbours.adjacent) if U else np.zeros(0, np.int64)).astype(np.int64)
        A_extra = sparse.csr_matrix((np.ones(len(adj_rows)), (adj_rows, adj_cols)), shape=(U, U))
        n_int = np.array([len(y) for y in ys], np.int64)
        group_n = np.zeros(n_groups, np.int64)
        np.add.at(group_n, labels_, n_int)
        N = (group_n[labels_] - n_int + (A_extra @ n_int.astype(float)).astype(np.int64)).astype(float)
        group_split = (labels_, n_groups, A_extra)
        groups = None
    else:
        lens = np.array([sum(1 for v in nbrs[u] if v != u) for u in range(U)])
        rows_ = np.repeat(np.arange(U), lens)
        cols_ = np.fromiter((int(v) for u in range(U) for v in nbrs[u] if v != u), dtype=np.int64,
                            count=int(lens.sum()))
        A = sparse.csr_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(U, U))
        N = A @ n
    if groups is not None:
        labels_ = np.unique(np.asarray(groups), return_inverse=True)[1].ravel()
        same = labels_[rows_] == labels_[cols_]
        sizes = np.bincount(labels_)
        same_keys = rows_[same] * U + cols_[same]
        # Every ordered pair of distinct tasks in a group is a neighbour pair, exactly once.
        if len(same_keys) == int((sizes * (sizes - 1)).sum()) and len(np.unique(same_keys)) == len(same_keys):
            extra = ~same
            A_extra = sparse.csr_matrix((np.ones(int(extra.sum())), (rows_[extra], cols_[extra])), shape=(U, U))
            group_split = (labels_, len(sizes), A_extra)
    # Every row's task and grid position, ordered by grid position: a block's counts "rows <= y" are the
    # rows before the block plus a cumulative histogram inside it (integer counts, so exact).
    task_of = np.repeat(np.arange(U), [len(y) for y in ys])
    pos = np.searchsorted(grid, allrows)
    order = np.argsort(pos, kind="stable"); pos, task_of = pos[order], task_of[order]
    if block is None:
        block = int(max(256, min(G, max_cells // max(U, 1))))
    block = max(int(block), 2)
    # Column blocks [c0, c1). A one-column block is folded into the previous one: numpy sums a
    # single column in a different order (pairwise) than a block's columns (row by row), and the
    # result must not depend on the block size.
    starts = list(range(0, G, block))
    if len(starts) > 1 and G - starts[-1] == 1:
        starts.pop()
    bounds = list(zip(starts, starts[1:] + [G]))
    two = n >= 2; ok = (n >= 1) & (N >= 1)
    n_two = n[two][:, None]; den_two = (n[two] - 1).sum()
    v = 1 / n[ok] + 1 / N[ok]; w = 1 / v; wsum = w.sum()
    w_estimable = bool(den_two > 0)
    h_estimable = w_estimable and bool(wsum > 0)
    sigma2 = np.empty(G); H2raw = np.empty(G)
    counted = np.zeros(U, np.int64); done = 0  # rows before the current block, per task (exact integers)
    for c0, c1 in bounds:
        g = grid[c0:c1]
        lo = np.searchsorted(pos, c0, side="left"); hi = np.searchsorted(pos, c0 + len(g), side="left")
        counted += np.bincount(task_of[done:lo], minlength=U); done = lo
        base = counted.astype(float)
        hist = np.zeros((U, len(g)))
        np.add.at(hist, (task_of[lo:hi], pos[lo:hi] - c0), 1.0)
        C = base[:, None] + np.cumsum(hist, axis=1)
        if group_split is None:
            Cref = A @ C
        else:
            labels_, n_groups, A_extra = group_split
            totals = np.zeros((n_groups, C.shape[1]))
            np.add.at(totals, labels_, C)
            Cref = (totals[labels_] - C) + A_extra @ C
        with np.errstate(invalid="ignore", divide="ignore"):
            F = C / n[:, None]
            Fref = Cref / N[:, None]
        if not w_estimable:
            break  # nothing below is estimable; both components are reported as NaN
        sigma2[c0:c0 + len(g)] = (n_two * F[two] * (1 - F[two])).sum(axis=0) / den_two
        if h_estimable:
            d2 = (F[ok] - Fref[ok]) ** 2
            H2raw[c0:c0 + len(g)] = (w[:, None] * (d2 - sigma2[c0:c0 + len(g)][None, :] * v[:, None])
                                     ).sum(axis=0) / wsum
    W = float((sigma2[:-1] * dy).sum()) if w_estimable else np.nan
    H_raw = float((H2raw[:-1] * dy).sum()) if h_estimable else np.nan
    H = max(0.0, H_raw) if h_estimable else np.nan
    kappa = W / H if h_estimable and H > 0 else np.inf
    return kappa, {"W": W, "H_raw": H_raw, "H": H, "kappa": float(kappa), "grid": G,
                   "tasks_used": int(ok.sum()), "within_df": float(den_two),
                   "estimable": h_estimable}


def pooled_kappa(history):
    """``kappa`` from ``[(W, H_raw), ...]`` of the origins in the window, in calendar order.

    Each component is averaged over the origins where it is estimable (not NaN), then the
    heterogeneity is truncated once: ``kappa = mean(W) / max(0, mean(H_raw))``. A degenerate origin
    therefore contributes no information instead of making every later window infinite. When both
    components come from the same origins this is ``sum(W) / max(0, sum(H_raw))``, computed in that
    form. ``inf`` (full borrowing) when the pooled heterogeneity is not positive, or when no origin
    in the window has an estimable ``W`` or ``H_raw``.
    """
    Ws = [x for x, _ in history if np.isfinite(x)]
    Hs = [y for _, y in history if np.isfinite(y)]
    if not Ws or not Hs:
        return np.inf
    Wsum, Hsum = sum(Ws), sum(Hs)
    if len(Ws) == len(Hs):
        Hsum = max(0.0, Hsum)
        return Wsum / Hsum if Hsum > 0 else np.inf
    Wbar, Hbar = Wsum / len(Ws), max(0.0, Hsum / len(Hs))
    return Wbar / Hbar if Hbar > 0 else np.inf


# --------------------------------------------------------------------------------- exact-risk model
class ExactPinballRisk:
    """Shrunk task references on one grid, and the exact expected pinball risk of pool quantiles.

    The grid is the sorted distinct revision values of the origin. A pool's reference is the
    row-weighted mixture of its tasks' references, held in one of two representations:

    * dense, ``(n_P, w, cw, cwx, cache)`` on the full grid: candidates are scored in one vectorized
      batch, fastest when the grid is small (NHSN, NSSP, dengue);
    * sparse, ``(n_P, idx, w, cw, cwx, cache)`` on the grid points where the pool has mass, with
      ``cw``, ``cwx`` the running sums of ``w`` and ``w x``: memory and work scale with a pool's own
      support, needed when the grid is large (CHNG fraction has ~5e5 grid points).

    Both give bit-identical values. A dense running sum only adds exact zeros between support points,
    so its value at any grid point is the sparse running sum at the last support point at or before
    it; merged weights use the same products and sums; and each order-statistic window, mass and risk
    term is computed with the same operations in the same order. ``representation="auto"`` uses dense
    while one worker's pool arrays (tasks x grid x 3 doubles) fit in ``dense_bytes``.
    """

    def __init__(self, ys, nbrs, kappa, tail=1e-12, representation="auto", dense_bytes=512e6,
                 numba=None):
        from scipy.special import betainc, betaincinv
        self._betainc, self._betaincinv, self.tail = betainc, betaincinv, tail
        self._bound_cache = {}
        n = np.array([len(y) for y in ys]); self.n = n
        allrows = np.concatenate([y for y in ys if len(y)]) if any(len(y) for y in ys) else np.zeros(1)
        self.grid = np.unique(allrows)
        G = len(self.grid)
        # Every task's grid positions, concatenated in task order: a neighbour's rows are one slice.
        pos_all = np.searchsorted(self.grid, allrows) if any(len(y) for y in ys) else np.zeros(0, np.int64)
        offset = np.r_[0, np.cumsum(n)].astype(np.int64)
        # Task references are built when a pool state needs them (init_state), not stored for every
        # task: with every same-lag task a neighbour, each reference spans nearly its whole lag group.
        self._ys_len, self._pos_all, self._offset, self._kappa, self._nbrs = n, pos_all, offset, kappa, nbrs
        self._groups = None
        lag_neighbours = _lag_neighbours(nbrs)
        from . import _merge_kernels
        if lag_neighbours is not None and _merge_kernels.AVAILABLE:
            # Per lag group: its tasks' grid positions as (sorted distinct position, row count), and
            # its total rows. A task's neighbour counts are then the group's minus its own plus its
            # adjacent tasks' -- integers, so exact.
            groups = []
            for members in lag_neighbours.members:
                rows = [pos_all[offset[v]:offset[v + 1]] for v in members if n[v]]
                pos = np.concatenate(rows) if rows else np.zeros(0, np.int64)
                ui, cnt = np.unique(pos, return_counts=True)
                groups.append((ui.astype(np.int64), cnt.astype(np.int64), int(n[members].sum())))
            self._groups = (lag_neighbours, groups)
        self.G = G
        if representation == "auto":
            representation = "dense" if len(ys) * G * 24 <= dense_bytes else "sparse"
        if representation not in ("dense", "sparse"):
            raise ValueError(f"representation must be 'auto', 'dense' or 'sparse', got {representation!r}")
        self.dense = representation == "dense"
        # Optional compiled scoring of sparse states (identical values; see _merge_kernels).
        from . import _merge_kernels
        self.numba = (not self.dense) and _merge_kernels.AVAILABLE and (numba is None or bool(numba))

    def task_reference(self, u):
        """Task ``u``'s shrunk reference as (grid positions, weights), weights summing to 1.

        ``lambda_u`` times its own rows' empirical distribution plus ``1 - lambda_u`` times its
        neighbours' pooled rows. Each grid point's weight is the sum, in input order, of ``lambda_u /
        n_u`` for every own row there and then ``(1 - lambda_u) / m_u`` for every neighbour row there
        (``np.bincount`` over own rows first, then the neighbours' rows): identical values whether the
        neighbour rows are listed (explicit neighbours) or counted per lag group (LagNeighbours).
        """
        n, pos_all, offset, kappa = self._ys_len, self._pos_all, self._offset, self._kappa
        ny = int(n[u])
        if self._groups is None:
            nb = np.asarray(self._nbrs[u], np.int64)
            nb = nb[(nb != u) & (n[nb] > 0)] if len(nb) else nb
            m = int(n[nb].sum())
            lam = 1.0 if (m == 0 or kappa == 0) else (ny / (ny + kappa) if ny else 0.0)
            # Own rows first, then each neighbour's rows in neighbour order, with the same weights
            # as one np.full per neighbour: bincount adds them in this input order, as before.
            idx, wt = [], []
            if ny and lam > 0:
                idx.append(pos_all[offset[u]:offset[u + 1]]); wt.append(np.full(ny, lam / ny))
            if m and lam < 1:
                lens = n[nb]
                starts = np.repeat(offset[nb] - np.r_[0, np.cumsum(lens)[:-1]], lens)
                idx.append(pos_all[starts + np.arange(m)]); wt.append(np.full(m, (1 - lam) / m))
            if idx:
                i = np.concatenate(idx); w_ = np.concatenate(wt)
                ui, inv = np.unique(i, return_inverse=True)
                return ui, np.bincount(inv, weights=w_)
            return np.zeros(0, int), np.zeros(0)
        from ._merge_kernels import repeated_sums
        lag_neighbours, groups = self._groups
        g_pos, g_cnt, g_rows = groups[lag_neighbours.group[u]]
        adj = lag_neighbours.adjacent[u]
        adj = adj[n[adj] > 0] if len(adj) else adj
        m = g_rows - ny + int(n[adj].sum())
        lam = 1.0 if (m == 0 or kappa == 0) else (ny / (ny + kappa) if ny else 0.0)
        use_own, use_nb = bool(ny and lam > 0), bool(m and lam < 1)
        if not (use_own or use_nb):
            return np.zeros(0, int), np.zeros(0)
        own_pos, own_cnt = np.unique(pos_all[offset[u]:offset[u + 1]], return_counts=True)
        parts = [g_pos, own_pos] + [pos_all[offset[v]:offset[v + 1]] for v in adj]
        support = np.unique(np.concatenate(parts)) if len(parts) > 1 else g_pos
        k = np.zeros(len(support), np.int64)
        k[np.searchsorted(support, own_pos)] = own_cnt
        c = np.zeros(len(support), np.int64)
        c[np.searchsorted(support, g_pos)] = g_cnt
        c -= k                                    # the group's rows other than the task's own
        for v in adj:
            av, ac = np.unique(pos_all[offset[v]:offset[v + 1]], return_counts=True)
            c[np.searchsorted(support, av)] += ac
        if not use_own:
            k[:] = 0
        if not use_nb:
            c[:] = 0
        keep = (k > 0) | (c > 0)
        support, k, c = support[keep], k[keep], c[keep]
        a = lam / ny if use_own else 0.0
        b = (1 - lam) / m if use_nb else 0.0
        return support, repeated_sums(k, c, float(a), float(b))

    @property
    def task_w(self):
        """Every task's reference (built on demand; kept for inspection and tests)."""
        return [self.task_reference(u) for u in range(len(self._ys_len))]

    def _finish(self, nP, idx, w):
        cw = np.cumsum(w); cwx = np.cumsum(w * self.grid[idx])
        return (nP, idx, w, cw, cwx, {})

    def _finish_dense(self, nP, w):
        cw = np.cumsum(w); cwx = np.cumsum(w * self.grid)
        return (nP, w, cw, cwx, {})

    def init_state(self, members):
        nP = int(self.n[members].sum())
        if self.dense:
            w = np.zeros(self.G)
            for i in members:
                if self.n[i]:
                    ui, wt = self.task_reference(i); np.add.at(w, ui, wt * self.n[i] / nP)
            return self._finish_dense(nP, w)
        parts = [(ui, wt * self.n[i] / nP) for i in members if self.n[i] for ui, wt in [self.task_reference(i)]]
        if not parts:
            return self._finish(nP, np.zeros(0, np.int64), np.zeros(0))
        all_idx = np.concatenate([p[0] for p in parts]); all_w = np.concatenate([p[1] for p in parts])
        idx, inv = np.unique(all_idx, return_inverse=True)
        w = np.zeros(len(idx))
        np.add.at(w, inv, all_w)  # in input order: the dense per-member np.add.at sequence
        return self._finish(nP, idx, w)

    def merge_state(self, sa, sb):
        nP = sa[0] + sb[0]
        if self.dense:
            return self._finish_dense(nP, sa[1] * (sa[0] / nP) + sb[1] * (sb[0] / nP))
        idx = np.union1d(sa[1], sb[1])
        wa = np.zeros(len(idx)); wa[np.searchsorted(idx, sa[1])] = sa[2]
        wb = np.zeros(len(idx)); wb[np.searchsorted(idx, sb[1])] = sb[2]
        return self._finish(nP, idx, wa * (sa[0] / nP) + wb * (sb[0] / nP))

    def _bounds(self, a, b):
        """CDF levels holding all but 2 * tail of the order statistic's mass; cached per (a, b)."""
        key = (a, b)
        if key not in self._bound_cache:
            self._bound_cache[key] = (self._betaincinv(a, b, self.tail),
                                      self._betaincinv(a, b, 1 - self.tail))
        return self._bound_cache[key]


def _running(st, j):
    """Dense running sums of ``w`` and ``w x`` at grid indices ``j`` (0 before the first support)."""
    p = np.searchsorted(st[1], j, side="right") - 1
    has = p >= 0
    pc = np.maximum(p, 0)
    if not len(st[1]):
        z = np.zeros(np.shape(j)); return z, z
    return np.where(has, st[3][pc], 0.0), np.where(has, st[4][pc], 0.0)


def _law_on(model, F, n, tau):
    """Order-statistic law on support points with CDF values F: window positions and masses."""
    k = max(int(np.ceil(n * tau - 1e-9)), 1); a, b = k, n - k + 1
    lo_p, hi_p = model._bounds(a, b)
    i0 = int(np.searchsorted(F, lo_p, side="left"))
    i1 = min(int(np.searchsorted(F, hi_p, side="left")) + 1, len(F))
    Fprev = F[i0 - 1] if i0 > 0 else 0.0
    cdf = model._betainc(a, b, np.clip(np.r_[Fprev, F[i0:i1]], 0, 1))
    return i0, i1, np.diff(cdf)


def _risk_at(model, st, j, tau):
    """Pinball risk of the pool reference at grid points j."""
    x = model.grid[j]
    below_w, below_wx = _running(st, j - 1)
    below_w = np.where(j > 0, below_w, 0.0); below_wx = np.where(j > 0, below_wx, 0.0)
    return tau * (st[4][-1] - x * st[3][-1]) - (below_wx - x * below_w)


def exact_own_risk(model, st, tau):
    """Expected risk of a pool's own quantile estimate, ``R^_P(P)`` (cached in the state)."""
    if model.dense:
        return _own_risk_dense(model, st, tau)
    key = ("own", tau)
    if key not in st[5]:
        F = st[3] / st[3][-1]
        i0, i1, mass = _law_on(model, F, st[0], tau)
        j = st[1][i0:i1]
        st[5][key] = float((_risk_at(model, st, j, tau) / st[3][-1] * mass).sum())
    return st[5][key]


def exact_delta_batch(model, sa, scs, tau):
    """``Delta_tau(A, C)`` for every candidate state in ``scs``: the compiled kernel for sparse states
    when numba is available (identical values; see ``_merge_kernels``), else the numpy reference."""
    if getattr(model, "numba", False):
        from ._merge_kernels import delta_batch_sparse
        return delta_batch_sparse(model, sa, scs, tau, exact_own_risk)
    return _exact_delta_batch_numpy(model, sa, scs, tau)


#: Skip the exact score of candidates that provably cannot change the greedy selection (Delta >= 0,
#: or dominated by an earlier candidate's upper bound); see ``BoundScorer`` and ``greedy_merge``. ``PRUNE_CHECK`` also scores every pruned pair exactly and asserts Delta >= 0.
import os as _os
# EXPERIMENTAL, off by default: the proof that a pruned pair has Delta >= 0 rests on a rounding margin
# (1e-9 of the risk scale) that is verified empirically, not bounded formally. Enable with
# AUTODELPHIRF_STAGE2_PRUNE=1; AUTODELPHIRF_STAGE2_PRUNE_CHECK=1 also scores every pruned pair and asserts.
PRUNE_NONNEGATIVE = _os.environ.get("AUTODELPHIRF_STAGE2_PRUNE", "0") == "1"
PRUNE_CHECK = _os.environ.get("AUTODELPHIRF_STAGE2_PRUNE_CHECK", "0") == "1"


def own_quantile(model, st, tau):
    """A sparse state's tau-quantile grid index (its first support point with CDF >= tau, where its
    pinball risk is smallest) and its normalized risk there (cached in the state)."""
    key = ("q*", tau)
    if key not in st[5]:
        F = st[3] / st[3][-1]
        j = st[1][min(int(np.searchsorted(F, tau, side="left")), len(F) - 1)]
        st[5][key] = (int(j), float(_risk_at(model, st, np.array([j]), tau)[0] / st[3][-1]))
    return st[5][key]


class BoundScorer:
    """Scores for the greedy merge with pruning (``PRUNE_NONNEGATIVE``): cheap safe bounds of every
    candidate's Delta, and exact Deltas only where the selection needs them (see ``greedy_merge``).

    ``bounds`` returns (lower, upper) with the rounding margin applied outward, so the true Delta lies
    in [lower, upper]; (-inf, +inf) where the fused kernel's conditions do not hold. ``PRUNE_CHECK``
    scores every candidate exactly as well and asserts that it lies within its bounds.
    """

    def __init__(self, model, tau):
        from . import _merge_kernels
        self.model, self.tau = model, tau
        self.table = _merge_kernels.StateTable(model, tau, exact_own_risk, lambda st, t: own_quantile(model, st, t))

    def register(self, pid, st):
        """Write a new pool state's bound inputs into the per-quantile table (once per state)."""
        self.table.add(int(pid), st)

    def bounds_ids(self, a, sa, cands, states=None):
        """``bounds`` for pool ``a`` against pool ids ``cands`` (int64 array), from the state table."""
        from . import _merge_kernels
        out = None
        if getattr(self.model, "numba", False) and len(cands):
            out = _merge_kernels.delta_bounds_table(self.model, self.table, int(a), sa, cands)
        if out is None:
            return np.full(len(cands), -np.inf), np.full(len(cands), np.inf)
        lb, ub, margin = out
        lower, upper = lb - margin, ub + margin
        if PRUNE_CHECK and states is not None:
            exact = exact_delta_batch(self.model, sa, [states[int(c)] for c in cands], self.tau)
            if np.any(exact < lower) or np.any(exact > upper):
                raise AssertionError("an exact Delta lies outside its bounds")
        return lower, upper

    def bounds(self, sa, scs):
        from . import _merge_kernels
        out = None
        if getattr(self.model, "numba", False) and len(scs):
            out = _merge_kernels.delta_bounds(self.model, sa, scs, self.tau, exact_own_risk,
                                              lambda st, t: own_quantile(self.model, st, t))
        if out is None:
            return np.full(len(scs), -np.inf), np.full(len(scs), np.inf)
        lb, ub, margin = out
        lower, upper = lb - margin, ub + margin
        if PRUNE_CHECK:
            exact = exact_delta_batch(self.model, sa, scs, self.tau)
            if np.any(exact < lower) or np.any(exact > upper):
                raise AssertionError("an exact Delta lies outside its bounds")
        return lower, upper

    def exact(self, sa, scs):
        return exact_delta_batch(self.model, sa, scs, self.tau)


_KEY = np.int64(1) << 32   # pair key: smaller pool id * 2^32 + larger pool id


def _needs_exact(lower, upper, exact_known):
    """Candidates (in selection order) whose exact Delta can change the selection.

    The selection replaces its running best b (starting at 0) by a candidate only if Delta < b - 1e-12 |b|.
    After any candidate e has been considered, b <= Delta_e / (1 + 1e-12) when Delta_e < 0 (b <= 0 always),
    so a later candidate c can replace b only if Delta_c < Delta_e <= upper_e. Hence c never replaces the
    running best, and its value cannot matter, if lower_c >= min(0, min over earlier e of upper_e). This
    uses only earlier candidates: a temporary best changes later decisions, so later ones cannot be used.
    """
    shifted = np.empty(len(upper)); shifted[:1] = 0.0; shifted[1:] = upper[:-1]
    bound = np.minimum(np.minimum.accumulate(shifted), 0.0)
    skip = lower >= bound
    return ~skip & ~exact_known, skip


def _exact_delta_batch_numpy(model, sa, scs, tau):
    """``Delta_tau(A, C)`` for every candidate state in ``scs``.

    For each candidate, on the union of the two supports (where the merged CDF can rise): the merged
    CDF; the order statistic's window from the first union points whose CDF reaches the bounds (the
    dense CDF is flat between them, so these are the dense window ends); its mass from one
    ``betainc`` call; and the risks of ``A`` and ``C`` at the window points. Values are bit-identical
    to the dense full-grid computation.
    """
    if model.dense:
        return _delta_batch_dense(model, sa, scs, tau)
    out = np.zeros(len(scs))
    if sa[0] == 0:
        return out
    nA = sa[0]; twA = sa[3][-1]; ownA = None
    for c, sc in enumerate(scs):
        if sc[0] == 0:
            continue
        n = nA + sc[0]; pa = nA / n; pb = sc[0] / n; twC = sc[3][-1]
        denom = pa * twA + pb * twC
        U = np.union1d(sa[1], sc[1])
        cwA_U, _ = _running(sa, U); cwC_U, _ = _running(sc, U)
        F = (pa * cwA_U + pb * cwC_U) / denom
        k = max(int(np.ceil(n * tau - 1e-9)), 1); a_, b_ = k, n - k + 1
        lo, hi = model._bounds(int(a_), int(b_))
        p0 = int(np.searchsorted(F >= lo, True)) if (F >= lo).any() else len(U)
        p1 = int(np.argmax(F >= hi)) if (F >= hi).any() else len(U) - 1
        sel = np.arange(p0, p1 + 1)
        if not len(sel):
            ra = rb = 0.0
        else:
            cols = U[sel]
            Fprev = F[p0 - 1] if p0 > 0 else 0.0
            Bprev = model._betainc(float(a_), float(b_), np.clip(Fprev, 0, 1))
            B = model._betainc(float(a_), float(b_), np.clip(F[sel], 0, 1))
            prevB = np.r_[Bprev, B[:-1]]
            mass = B - prevB
            x = model.grid[cols]; hp = cols > 0
            bA_w, bA_wx = _running(sa, cols - 1); bC_w, bC_wx = _running(sc, cols - 1)
            rA = tau * (sa[4][-1] - x * twA) - (np.where(hp, bA_wx, 0.0) - x * np.where(hp, bA_w, 0.0))
            rC = tau * (sc[4][-1] - x * twC) - (np.where(hp, bC_wx, 0.0) - x * np.where(hp, bC_w, 0.0))
            ra = float((rA / twA * mass).sum()); rb = float((rC / twC * mass).sum())
        if ownA is None:
            ownA = exact_own_risk(model, sa, tau)
        out[c] = pa * (ra - ownA) + pb * (rb - exact_own_risk(model, sc, tau))
    return out


# ----------------------------------------------------- dense representation (small grids)
def _support_dense(st):
    """Grid indices where a pool's reference has mass (cached in the state's dict)."""
    d = st[4]
    if "_supp" not in d:
        d["_supp"] = np.flatnonzero(st[1] > 0)
    return d["_supp"]


def _risk_at_dense(model, st, j, tau):
    """Pinball risk of the pool reference at grid points j."""
    x = model.grid[j]; cw, cwx = st[2], st[3]
    below_w = np.where(j > 0, cw[np.maximum(j - 1, 0)], 0.0)
    below_wx = np.where(j > 0, cwx[np.maximum(j - 1, 0)], 0.0)
    return tau * (cwx[-1] - x * cw[-1]) - (below_wx - x * below_w)


def _own_risk_dense(model, st, tau):
    """Expected risk of a pool's own quantile estimate, ``R^_P(P)`` (cached in the state)."""
    key = ("own", tau)
    if key not in st[4]:
        supp = _support_dense(st)
        F = st[2][supp] / st[2][-1]
        i0, i1, mass = _law_on(model, F, st[0], tau)
        j = supp[i0:i1]
        st[4][key] = float((_risk_at_dense(model, st, j, tau) / st[2][-1] * mass).sum())
    return st[4][key]


def _delta_batch_dense(model, sa, scs, tau):
    """``Delta_tau(A, C)`` for every candidate state in ``scs``, computed together.

    Merged CDFs of all candidates form one matrix on the grid; each candidate's window comes from counts
    of grid points below the bounds; one ``betainc`` call covers the union-support points inside the
    windows; masses are differences of consecutive points within a candidate. Values are bit-identical to
    scoring the candidates one at a time.
    """
    out = np.zeros(len(scs))
    if sa[0] == 0:
        return out
    idx = [c for c, s_ in enumerate(scs) if s_[0] != 0]
    if not idx:
        return out
    G = model.G
    nA = sa[0]; nb = np.array([scs[c][0] for c in idx], np.int64); n = nA + nb
    pa = nA / n; pb = nb / n
    cwA, cwxA = sa[2], sa[3]; twA = cwA[-1]
    CW = np.stack([scs[c][2] for c in idx]); CWX = np.stack([scs[c][3] for c in idx]); twC = CW[:, -1]
    denom = pa * twA + pb * twC
    F = (pa[:, None] * cwA[None, :] + pb[:, None] * CW) / denom[:, None]
    k = np.maximum(np.ceil(n * tau - 1e-9).astype(np.int64), 1); a_ = k; b_ = n - k + 1
    bounds = np.array([model._bounds(int(x), int(y)) for x, y in zip(a_, b_)])
    i0 = (F < bounds[:, :1]).sum(axis=1)               # first grid index with F >= lo
    i1 = (F < bounds[:, 1:2]).sum(axis=1)              # first grid index with F >= hi (inclusive)
    supp = (sa[1] > 0)[None, :] | (np.stack([scs[c][1] for c in idx]) > 0)
    j = np.arange(G)[None, :]
    sel = supp & (j >= i0[:, None]) & (j <= i1[:, None])
    r_idx, cols = np.nonzero(sel)
    Fprev = np.where(i0 > 0, F[np.arange(len(idx)), np.maximum(i0 - 1, 0)], 0.0)
    Bprev = model._betainc(a_.astype(float), b_.astype(float), np.clip(Fprev, 0, 1))
    B = model._betainc(a_[r_idx].astype(float), b_[r_idx].astype(float), np.clip(F[r_idx, cols], 0, 1))
    first = np.r_[True, r_idx[1:] != r_idx[:-1]]
    prevB = np.r_[0.0, B[:-1]]; prevB[first] = Bprev[r_idx[first]]
    mass = B - prevB
    x = model.grid[cols]; hp = cols > 0; cp = np.maximum(cols - 1, 0)
    rA = tau * (cwxA[-1] - x * cwA[-1]) - (np.where(hp, cwxA[cp], 0.0) - x * np.where(hp, cwA[cp], 0.0))
    rC = tau * (CWX[r_idx, -1] - x * CW[r_idx, -1]) - (
        np.where(hp, CWX[r_idx, cp], 0.0) - x * np.where(hp, CW[r_idx, cp], 0.0))
    termA = rA / twA * mass; termC = rC / twC[r_idx] * mass
    starts = np.searchsorted(r_idx, np.arange(len(idx)), side="left")
    ends = np.searchsorted(r_idx, np.arange(len(idx)), side="right")
    ownA = _own_risk_dense(model, sa, tau)
    for r, c in enumerate(idx):
        if ends[r] == starts[r]:
            ra = rb = 0.0
        else:
            ra = float(termA[starts[r]:ends[r]].sum()); rb = float(termC[starts[r]:ends[r]].sum())
        out[c] = pa[r] * (ra - ownA) + pb[r] * (rb - _own_risk_dense(model, scs[c], tau))
    return out


# ------------------------------------------------------------------------------------------ greedy
def _members_by_label(labels):
    """``{label: np.flatnonzero(labels == label)}`` for every label in ascending order, from one stable
    sort instead of one scan of all tasks per label."""
    labels = np.asarray(labels)
    order = np.argsort(labels, kind="stable")
    keys, starts = np.unique(labels[order], return_index=True)
    return {int(k): order[i:j] for k, i, j in zip(keys, starts, np.r_[starts[1:], len(order)])}


def stage2_scan_record() -> bool:
    """Opt-in (``AUTODELPHIRF_STAGE2_SCAN_RECORD=1``): Stage 2 without the pair cache (see ``greedy_merge``)."""
    return _os.environ.get("AUTODELPHIRF_STAGE2_SCAN_RECORD", "0") == "1"


def stage2_state_dir():
    """Opt-in (``AUTODELPHIRF_STAGE2_STATE_DIR``, a directory): keep the stage-1 pools' states in
    memory-mapped files there (``_mapped_initial_states``). Unset: in memory."""
    value = _os.environ.get("AUTODELPHIRF_STAGE2_STATE_DIR")
    if not value:
        return None
    if not _os.path.isdir(value):
        raise ValueError(f"AUTODELPHIRF_STAGE2_STATE_DIR is not a directory: {value!r}")
    return value


def _mapped_initial_states(model, members, directory):
    """The stage-1 pools' sparse states, each built by ``init_state`` as usual, written to four anonymous
    files in ``directory`` (positions, weights and the two running sums, each pool's run contiguous) and
    read back as arrays over a private memory map of them. The bytes are the states' own, so every value is
    the same as in memory; the arrays keep fixed addresses for the whole run (the scoring kernels read
    them in place), forked workers share the mapped pages, and the operating system keeps in memory only
    the pages in use, dropping clean pages under memory pressure instead of swapping. The weights are read
    only when a pool merges. Returns (states, the open files and maps, to keep alive)."""
    import mmap
    import tempfile
    names = ("idx", "w", "cw", "cwx")
    files = {k: tempfile.TemporaryFile(dir=directory) for k in names}   # removed when closed
    meta, offset = {}, 0
    for l, m in members.items():
        st = model.init_state(m)
        if st[1].dtype != np.int64:
            raise TypeError("sparse state positions must be int64")
        for k, arr in zip(names, st[1:5]):
            files[k].write(np.ascontiguousarray(arr).tobytes())
        meta[l] = (st[0], offset, len(st[1]))
        offset += len(st[1])
    if offset == 0:
        for f in files.values():
            f.close()
        return {l: model.init_state(m) for l, m in members.items()}, None
    maps = {}
    for k in names:
        files[k].flush()
        maps[k] = mmap.mmap(files[k].fileno(), 0, access=mmap.ACCESS_COPY)
    dtypes = {"idx": np.int64, "w": np.float64, "cw": np.float64, "cwx": np.float64}
    states = {}
    for l, (nP, start, length) in meta.items():
        arrays = [np.frombuffer(maps[k], dtypes[k], count=length, offset=8 * start) for k in names]
        states[l] = (nP, *arrays, {})
    return states, (files, maps)


class _MappedArena:
    """Merged pools' states in memory-mapped segment files (opt-in with ``AUTODELPHIRF_STAGE2_STATE_DIR``).

    A merged state is copied, byte for byte, into the current segment (an anonymous file in ``directory``
    of ``SEGMENT`` bytes, or of the state's size if larger, mapped once and never remapped, so the arrays
    keep their addresses) and used from there. Each segment counts its live states; a segment that is not
    the current one is dropped when its last state is merged away (its file is removed once the last view
    of it is gone). Values are those of the state, so the greedy's choices are the same."""

    SEGMENT = 64 * 1024 ** 2

    def __init__(self, directory):
        self.directory = directory
        self.current = None                 # [file, map, used bytes, live states]
        self.of = {}                        # pool id -> its segment

    def _segment(self, need):
        import mmap
        import tempfile
        size = max(self.SEGMENT, need)
        f = tempfile.TemporaryFile(dir=self.directory)
        f.truncate(size)
        self.current = [f, mmap.mmap(f.fileno(), size), 0, 0]

    def adopt(self, pid, st):
        arrays = st[1:5]
        need = sum(a.nbytes for a in arrays)
        if self.current is None or self.current[2] + need > len(self.current[1]):
            if self.current is not None and self.current[3] == 0:
                self.current[0].close()
            self._segment(need)
        seg = self.current
        views = []
        for a in arrays:
            v = np.frombuffer(seg[1], dtype=a.dtype, count=len(a), offset=seg[2])
            v[:] = a
            views.append(v)
            seg[2] += a.nbytes
        seg[3] += 1
        self.of[pid] = seg
        return (st[0], *views, st[5])

    def release(self, pid):
        seg = self.of.pop(pid, None)
        if seg is None:
            return
        seg[3] -= 1
        if seg[3] == 0 and seg is not self.current:
            seg[0].close()                  # the file goes once its map is no longer viewed


#: Selective Stage 2 (opt-in, AUTODELPHIRF_STAGE2_SELECTIVE=1): pools with at least this many episodes
#: (unique location x reference date) never start a merge; they stay candidates of sparser pools.
DEFAULT_INITIATOR_EPISODES = 1440


def stage2_initiator_episodes():
    """I* for selective Stage 2, or None (the default: every pool may start a merge).
    ``AUTODELPHIRF_STAGE2_SELECTIVE=1`` turns it on; ``AUTODELPHIRF_STAGE2_INITIATOR_EPISODES`` sets I*
    (default ``DEFAULT_INITIATOR_EPISODES``)."""
    if _os.environ.get("AUTODELPHIRF_STAGE2_SELECTIVE", "0") != "1":
        return None
    value = float(_os.environ.get("AUTODELPHIRF_STAGE2_INITIATOR_EPISODES", DEFAULT_INITIATOR_EPISODES))
    if not value > 0:
        raise ValueError(f"AUTODELPHIRF_STAGE2_INITIATOR_EPISODES must be positive, got {value!r}")
    return value


def task_episode_keys(tasks, rows, case_days):
    """Each task's sorted unique episodes as int64 keys (location code << 21 | day)."""
    codes = {}
    out = []
    for (geo, _), r in zip(tasks, rows):
        code = codes.setdefault(geo, len(codes))
        out.append(np.unique(np.asarray(case_days[r], np.int64)) + (np.int64(code) << 21))
    return out


def greedy_merge(labels, nbrs, rows_of, delta_batch, merge_state, init_state, initial_states=None, scorer=None,
                 initiator=None, scan_record=False, state_dir=None):
    """Greedy stage 2 for one quantile, starting from ``labels``.

    Each step's uncached candidates are scored in one ``delta_batch(state_a, [states])`` call. Pair
    values are cached by (pool id, pool id); pool ids are never reused, so a merged pool's pairs are
    dropped from the cache (they can never be read again). Returns relabelled pools (in order of each
    pool's first task) and merge statistics. ``initial_states`` (optional): the states of the
    ``labels`` pools, as ``init_state`` builds them, shared between quantiles.

    ``scan_record`` (optional, opt-in): no pair cache -- memory linear in the number of pools instead of
    pools x candidates. A pool that finds a candidate merges at once, so only a blocked pool is scanned
    again, and its scan had no leader: every candidate's Delta was >= 0 (the fold replaces only below
    ``bestc - 1e-12|bestc|`` from ``bestc = 0``). Its candidates still open then keep their states, hence
    their Deltas, and still cannot lead; any candidate it gained is a pool made later, whose id exceeds
    every id that existed at that scan and so comes after them in the id-ordered fold. So the pool keeps
    only the largest pool id at its last scan, and scores only candidates above it: the same selection as
    the full scan. Deltas are not reused between the two pools of a pair (more scoring, same pools).

    ``state_dir`` (optional, opt-in): keep merged pools' states in memory-mapped files there
    (``_MappedArena``); same values.

    A pool's candidates are the pools owning a structural neighbour of one of its tasks. With
    ``nbrs`` a ``LagNeighbours``, they are kept implicitly -- the open pools of each lag group the
    pool has a task in, plus the owners of its tasks' adjacent-lag neighbours -- instead of one
    explicit set per pool; the candidate sets, hence every choice, are the same.

    ``initiator`` (opt-in selective Stage 2): ``(task_episodes, threshold)``. A pool whose support -- its
    unique episodes, the union of its tasks' ``task_episodes`` keys -- is at least ``threshold`` never starts
    a merge (it is not put on the heap) but stays a candidate of other pools. None: every pool may start one.
    """
    owner = np.asarray(labels, int).copy()
    members = _members_by_label(owner)
    if initial_states is not None:
        state = {l: initial_states[l] for l in members}
    else:
        state = {l: init_state(m) for l, m in members.items()}

    def scored(batch, sa, cs):
        return batch(sa, [state[c] for c in cs])
    rows = {l: rows_of(m) for l, m in members.items()}
    first = {l: int(m.min()) for l, m in members.items()}
    next_id = max(members) + 1
    cache, blocked = {}, set()
    seen = {}       # scan_record: blocked pool -> the largest pool id when it was last scanned
    arena = _MappedArena(state_dir) if state_dir is not None else None
    partners = {}  # pool id -> pool ids it has a cached pair value with (stale ids allowed)
    n_merges = n_evals = n_bounds = 0
    # The open pool with the fewest rows (ties: earliest first task) from a min-heap with lazy deletion.
    # The key (rows, first) is unique per pool (first tasks differ), so this is the pool that min() over
    # all open pools picks. Entries of merged or blocked pools are skipped; unblocked pools are pushed again.
    if initiator is not None:
        task_episodes, min_support = initiator
        # Episodes of the pools still below min_support; support only grows by merging, so a pool that
        # reaches it is marked sufficient and its episodes are dropped.
        episodes, sufficient = {}, set()
        for l, m in members.items():
            e = np.unique(np.concatenate([task_episodes[i] for i in m])) if len(m) else np.zeros(0, np.int64)
            if len(e) >= min_support:
                sufficient.add(l)
            else:
                episodes[l] = e
        initiates = lambda l: l not in sufficient
    else:
        initiates = lambda l: True
    heap = [(rows[l], first[l], l) for l in members if initiates(l)]
    heapq.heapify(heap)
    if scorer is not None:
        from . import _merge_kernels as _mk
        import numba as _nb
        pc_index = _nb.typed.Dict.empty(key_type=_nb.types.int64, value_type=_nb.types.int64)
        pc_partners = _nb.typed.Dict.empty(key_type=_nb.types.int64, value_type=_nb.types.ListType(_nb.types.int64))
        pc_val = np.empty((1024, 3)); pc_free = np.empty(1024, np.int64)
        pc_nfree, pc_next = [0], [0]
        for l, st_ in state.items():
            scorer.register(l, st_)
    lag_neighbours = _lag_neighbours(nbrs)
    if lag_neighbours is not None:
        # Implicit pool graph: the pools holding a task of each lag group, each pool's lag groups, and
        # explicit edges for the adjacent-lag neighbours only (at most two per task).
        group = lag_neighbours.group
        group_pools, pool_groups = {}, {}
        for l, m in members.items():
            gs = set(group[m].tolist())
            pool_groups[l] = gs
            for g in gs:
                group_pools.setdefault(g, set()).add(l)
        adjacent = lag_neighbours.adjacent
        nbr_sizes = {}
        out_, in_ = {}, {l: set() for l in members}
        for l, m in members.items():
            nb = [adjacent[i] for i in m if len(adjacent[i])]
            out_[l] = set(owner[np.concatenate(nb)].tolist()) - {l} if nb else set()
            # Whether any task of the pool has a same-group neighbour (a group of size > 1).
            nbr_sizes[l] = any(len(lag_neighbours.members[g]) > 1 for g in pool_groups[l])
        for l, o in out_.items():
            for c in o:
                in_[c].add(l)

        def candidates(l):
            found = set(out_[l])
            if nbr_sizes[l]:
                for g in pool_groups[l]:
                    if len(lag_neighbours.members[g]) > 1:
                        found |= group_pools[g]
            found.discard(l)
            return found
    else:
        # Pool graph: out_[l] = pools owning a neighbour of one of l's tasks (l excluded), and in_[l] = pools
        # whose out_ contains l. Task neighbours need not be symmetric, so both directions are kept. Updated
        # at each merge, out_ equals the owners recomputed from the member tasks' neighbours.
        out_ = {}
        for l, m in members.items():
            nb = [nbrs[i] for i in m if len(nbrs[i])]
            out_[l] = set(owner[np.concatenate(nb)].tolist()) - {l} if nb else set()
        in_ = {l: set() for l in members}
        for l, o in out_.items():
            for c in o:
                in_[c].add(l)

        def candidates(l):
            return out_[l]
    while True:
        while heap and (heap[0][2] not in members or heap[0][2] in blocked):
            heapq.heappop(heap)
        if not heap:
            break
        a = heap[0][2]
        cands = sorted(candidates(a))
        if scan_record:
            last = seen.get(a)
            todo = cands if last is None else [c for c in cands if c > last]
            best, bestc = None, 0.0
            if todo and scorer is None:
                vals = scored(delta_batch, state[a], todo)
                n_evals += len(todo)
                for c, ch in zip(todo, vals):
                    ch = float(ch)
                    if ch < bestc - 1e-12 * abs(bestc):
                        best, bestc = c, ch
            elif todo:
                ca = np.asarray(todo, np.int64)
                lo_, up_ = scorer.bounds_ids(a, state[a], ca, state)
                n_bounds += len(ca)
                exact_vals = np.full(len(ca), np.nan)
                need, skip = _needs_exact(lo_, up_, np.zeros(len(ca), bool))
                idx = np.flatnonzero(need)
                if len(idx):
                    exact_vals[idx] = scored(scorer.exact, state[a], [todo[i] for i in idx])
                    n_evals += len(idx)
                for i in np.flatnonzero(~skip):   # the reference fold over the candidates that can matter
                    ch = exact_vals[i]
                    if ch < bestc - 1e-12 * abs(bestc):
                        best, bestc = todo[i], ch
            if best is None:
                seen[a] = next_id - 1
        elif scorer is None:
            todo = [c for c in cands if ((a, c) if a < c else (c, a)) not in cache]
            if todo:
                vals = scored(delta_batch, state[a], todo)
                pa_ = partners.setdefault(a, [])
                for c, v in zip(todo, vals):
                    cache[(a, c) if a < c else (c, a)] = float(v)
                    pa_.append(c); partners.setdefault(c, []).append(a)
                n_evals += len(todo)
            best, bestc = None, 0.0
            for c in cands:
                ch = cache[(a, c) if a < c else (c, a)]
                if ch < bestc - 1e-12 * abs(bestc):
                    best, bestc = c, ch
        else:
            # Bounds first; exact Deltas only for the candidates that can change the selection
            # (_needs_exact). Pair values live in a compiled cache: key -> slot of (lower, upper, exact|NaN).
            ca = np.asarray(cands, np.int64)
            keys = np.minimum(ca, a) * _KEY + np.maximum(ca, a)
            slot = np.empty(len(ca), np.int64)
            _mk.pair_cache_lookup(pc_index, keys, slot)
            miss = np.flatnonzero(slot < 0)
            if len(miss):
                need_cap = pc_next[0] + len(miss)
                if need_cap > len(pc_val):
                    grow = max(need_cap, 2 * len(pc_val))
                    pc_val = np.resize(pc_val, (grow, 3)); pc_free = np.resize(pc_free, grow)
                lo_, up_ = scorer.bounds_ids(a, state[a], ca[miss], state)
                new_slots = np.empty(len(miss), np.int64)
                pc_nfree[0], pc_next[0] = _mk.pair_cache_insert(pc_index, pc_partners, pc_free, pc_nfree[0], pc_next[0],
                                                                keys[miss], np.int64(a), ca[miss], new_slots)
                pc_val[new_slots, 0] = lo_; pc_val[new_slots, 1] = up_; pc_val[new_slots, 2] = np.nan
                slot[miss] = new_slots
                n_bounds += len(miss)
            rec = pc_val[slot]
            known = ~np.isnan(rec[:, 2])
            need, skip = _needs_exact(np.where(known, rec[:, 2], rec[:, 0]), np.where(known, rec[:, 2], rec[:, 1]), known)
            idx = np.flatnonzero(need)
            if len(idx):
                vals = scored(scorer.exact, state[a], [cands[i] for i in idx])
                pc_val[slot[idx], 2] = vals; rec[idx, 2] = vals
                n_evals += len(idx)
            best, bestc = None, 0.0
            for i in np.flatnonzero(~skip):   # the reference fold over the candidates that can matter
                ch = rec[i, 2]
                if ch < bestc - 1e-12 * abs(bestc):
                    best, bestc = cands[i], ch
        if best is None:
            blocked.add(a); continue
        if scan_record:
            seen.pop(a, None); seen.pop(best, None)
        new = next_id; next_id += 1
        m = np.sort(np.r_[members.pop(a), members.pop(best)])
        members[new] = m; owner[m] = new
        sa_, sb_ = state.pop(a), state.pop(best)
        state[new] = merge_state(sa_, sb_)
        del sa_, sb_
        if arena is not None:
            state[new] = arena.adopt(new, state[new])
            arena.release(a); arena.release(best)
        if scorer is not None:
            scorer.register(new, state[new])
        rows[new] = rows.pop(a) + rows.pop(best); first[new] = int(m.min())
        first.pop(a); first.pop(best)
        if initiator is not None:
            ea, eb = episodes.pop(a, None), episodes.pop(best, None)
            if a in sufficient or best in sufficient:
                sufficient.add(new)
            else:
                e = np.union1d(ea, eb)
                if len(e) >= min_support:
                    sufficient.add(new)
                else:
                    episodes[new] = e
            sufficient -= {a, best}
        blocked -= {a, best}
        gone = {a, best}
        for x in (a, best):  # retired ids: their cached pairs can never be read again
            if scorer is not None:
                pc_nfree[0] = _mk.pair_cache_retire(pc_index, pc_partners, pc_free, pc_nfree[0], np.int64(x))
                continue
            for p in partners.pop(x, ()):
                cache.pop((x, p) if x < p else (p, x), None)
        out_new = (out_.pop(a) | out_.pop(best)) - gone
        in_new = (in_.pop(a) | in_.pop(best)) - gone
        for y in in_new:
            o = out_[y]; o -= gone; o.add(new)
        for z in out_new:
            i_ = in_[z]; i_ -= gone; i_.add(new)
        out_[new] = out_new; in_[new] = in_new
        if lag_neighbours is not None:
            gs = pool_groups.pop(a) | pool_groups.pop(best)
            for g in gs:
                gp = group_pools[g]; gp -= gone; gp.add(new)
            pool_groups[new] = gs
            nbr_sizes[new] = nbr_sizes.pop(a) | nbr_sizes.pop(best)
            affected = candidates(new)
        else:
            # The owners of the merged tasks' neighbours: out_new, plus the new pool itself when a task
            # neighbours another merged task (it is not blocked, so that makes no difference below).
            affected = out_new
        for l in affected & blocked:  # unblocked: open again
            if initiates(l):
                heapq.heappush(heap, (rows[l], first[l], l))
        blocked -= affected
        if initiates(new):
            heapq.heappush(heap, (rows[new], first[new], new))
        n_merges += 1
    out = np.zeros(len(owner), int)
    for k, l in enumerate(sorted(members, key=lambda l: first[l])):
        out[members[l]] = k
    stats = {"merges": n_merges, "pair_evaluations": n_evals}
    if scorer is not None:
        stats["pair_bounds"] = n_bounds
    return out, stats


_JOB = None  # (labels, nbrs, rows_of, model, initial states, initiator, mapped files) shared with forked workers

#: Above this many tasks on the sparse representation, suggest installing numba (once per process).
NUMBA_SUGGEST_TASKS = 5000
_SUGGESTED = False


def _suggest_numba(model, tasks):
    """A one-time hint for large pooling problems that would run faster with the optional numba."""
    global _SUGGESTED
    from . import _merge_kernels
    if _SUGGESTED or model.dense or _merge_kernels.AVAILABLE or tasks < NUMBA_SUGGEST_TASKS:
        return
    _SUGGESTED = True
    print(f"Note: BV-Pinball-Q pooling has {tasks:,} tasks here. Installing the optional numba "
          "package (pip install 'autodelphirf[fast]') compiles its merge scoring, with identical "
          "pools, and can shorten long runs considerably.", flush=True)


def _warm_compiled_scoring():
    """Compile the numba merge-scoring kernels (and run the betainc self-check) in this process, on a
    throwaway two-task model, so forked workers inherit them instead of each compiling its own. The
    kernels with scipy's function pointer cannot be cached on disk. No effect on any result."""
    ys = [np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.5, 2.5, 3.5])]
    model = ExactPinballRisk(ys, [np.array([1]), np.array([0])], 1.0, representation="sparse")
    if model.numba:
        a, b = model.init_state(np.array([0])), model.init_state(np.array([1]))
        exact_delta_batch(model, a, [b], 0.5)


def _one_quantile(tau):
    labels, nbrs, rows_of, model, initial_states, initiator, (state_dir, _mapped) = _JOB
    scorer = BoundScorer(model, tau) if (PRUNE_NONNEGATIVE and getattr(model, "numba", False)) else None
    return greedy_merge(labels, nbrs, rows_of,
                        lambda sa, scs: exact_delta_batch(model, sa, scs, tau),
                        model.merge_state, model.init_state, initial_states=initial_states, scorer=scorer,
                        initiator=initiator, scan_record=stage2_scan_record(), state_dir=state_dir)


def quantile_adaptive_partitions(labels, ys, nbrs, kappa, *, taus=QUANTILE_LEVELS, workers: int = 1,
                                 initiator=None):
    """One partition per quantile level, each grown greedily from the stage-1 ``labels``.

    ``initiator``: opt-in selective Stage 2, ``(task_episodes, I*)`` (see ``greedy_merge``); None (default):
    the reference rule.

    ``workers`` > 1 runs the quantiles in that many forked processes (where ``fork`` is available);
    each quantile's result does not depend on it.
    """
    global _JOB
    n = np.array([len(y) for y in ys])
    model = ExactPinballRisk(ys, nbrs, kappa)
    _suggest_numba(model, len(ys))
    labels = np.asarray(labels, int)
    # Every quantile starts from the same stage-1 pools: their states are built once here (and shared
    # with forked workers) instead of once per quantile. init_state is deterministic, so the states
    # are the ones each quantile would build.
    # Opt-in (AUTODELPHIRF_STAGE2_STATE_DIR): the stage-1 pools' states (``_mapped_initial_states``) and
    # each quantile's merged states (``_MappedArena``) in memory-mapped files there instead of in memory;
    # sparse states only. Same values.
    directory = stage2_state_dir()
    mapped = None
    if directory is not None and not model.dense:
        initial_states, mapped = _mapped_initial_states(model, _members_by_label(labels), directory)
    else:
        initial_states = {l: model.init_state(m) for l, m in _members_by_label(labels).items()}
    _JOB = (labels, nbrs, lambda m: int(n[m].sum()), model, initial_states, initiator,
            (directory if mapped is not None else None, mapped))
    try:
        if workers > 1 and "fork" in mp.get_all_start_methods():
            if model.numba:
                _warm_compiled_scoring()  # forked workers inherit the compiled kernel and its self-check
            with mp.get_context("fork").Pool(min(int(workers), len(taus))) as pool:
                results = pool.map(_one_quantile, list(taus))
        else:
            results = [_one_quantile(t) for t in taus]
    finally:
        _JOB = None
    return {float(t): r for t, r in zip(taus, results)}


__all__ = ["QUANTILE_LEVELS", "ExactPinballRisk", "quantile_adaptive_partitions", "cdf_credibility", "round_targets",
           "exact_delta_batch", "greedy_merge", "pooled_kappa", "revision_targets"]
