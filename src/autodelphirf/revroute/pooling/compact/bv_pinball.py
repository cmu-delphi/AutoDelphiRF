"""BV-Pinball-Q: quantile-specific bias--variance pooling after RevRoute's similarity stage.

Builds one partition per quantile
level (it replaced the earlier fixed minimum pool size). The method uses one similarity structure and one loss:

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

from .settings import (DEFAULT_INITIATOR_EPISODES, stage2_initiator_episodes, stage2_prune, stage2_search,  # noqa: F401
                       stage2_prune_check, stage2_state_dir, stage2_tolerance)
import heapq
import multiprocessing as mp
from time import perf_counter

import numpy as np
import pandas as pd

# Shared with the reference backend (``revroute.pooling.shared``).
from ..shared.bv_pinball import (warm_compiled_scoring, _delta_batch_dense, exact_delta_batch, _exact_delta_batch_numpy,
                               exact_own_risk, peak_memory_gb, STAGE2_TIMINGS, _law_on, _own_risk_dense, pooled_kappa,
                               QUANTILE_LEVELS, revision_targets, _risk_at, _risk_at_dense,
                               round_targets, _running, _suggest_numba, _support_dense)  # noqa: F401


def _lag_neighbours(nbrs):
    """``nbrs`` when it is the implicit lag-group neighbourhood (``clustering.LagNeighbours``)."""
    from .clustering import LagNeighbours
    return nbrs if isinstance(nbrs, LagNeighbours) else None


def _sweep_neighbours(nbrs, groups=None):
    """The lag-group neighbourhood the sweep scans: ``nbrs`` itself when it is a ``LagNeighbours``; from
    explicit ``N_0`` lists, the one built with each task's lag group ``groups`` (a group's members, and
    each task's neighbours in other groups as its adjacent-lag links), which scans the same groups and
    location chains; None without ``groups``."""
    lag = _lag_neighbours(nbrs)
    if lag is not None or groups is None:
        return lag
    from .clustering import LagNeighbours
    _, code = np.unique(np.asarray(groups), return_inverse=True)
    code = code.astype(np.int64)
    members = [np.flatnonzero(code == k) for k in range(int(code.max()) + 1)] if len(code) else []
    adjacent = [np.asarray([v for v in nbrs[u] if code[v] != code[u]], np.int64) for u in range(len(code))]
    return LagNeighbours(code, members, adjacent)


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
            # as one np.full per neighbour: bincount adds them in this input order.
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


#: Skip the exact score of candidates that provably cannot change the greedy selection (Delta >= 0, or
#: dominated by an earlier candidate's upper bound): see ``BoundScorer``, ``_needs_exact`` and ``settings``.
#: ``PRUNE_CHECK`` also scores every pruned pair exactly and asserts.
PRUNE_NONNEGATIVE = stage2_prune()
PRUNE_CHECK = stage2_prune_check()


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

    def exact(self, sa, scs):
        return exact_delta_batch(self.model, sa, scs, self.tau)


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


# ------------------------------------------------------------------------------------------ greedy
def _members_by_label(labels):
    """``{label: np.flatnonzero(labels == label)}`` for every label in ascending order, from one stable
    sort instead of one scan of all tasks per label."""
    labels = np.asarray(labels)
    order = np.argsort(labels, kind="stable")
    keys, starts = np.unique(labels[order], return_index=True)
    return {int(k): order[i:j] for k, i, j in zip(keys, starts, np.r_[starts[1:], len(order)])}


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


def task_episode_keys(tasks, rows, case_days):
    """Each task's sorted unique episodes as int64 keys (location code << 21 | day)."""
    codes = {}
    out = []
    for (geo, _), r in zip(tasks, rows):
        code = codes.setdefault(geo, len(codes))
        out.append(np.unique(np.asarray(case_days[r], np.int64)) + (np.int64(code) << 21))
    return out


def greedy_merge(labels, nbrs, rows_of, delta_batch, merge_state, init_state, initial_states=None, scorer=None,
                 initiator=None, state_dir=None):
    """Greedy stage 2 for one quantile, starting from ``labels``: the same merges and partitions as the
    reference ``bv_pinball.greedy_merge``. Returns relabelled pools (in order of each pool's first task)
    and merge statistics. ``initial_states`` (optional): the states of the ``labels`` pools, as
    ``init_state`` builds them, shared between quantiles.

    No pair values are cached, so memory is linear in the number of pools. A pool that finds a candidate
    merges at once, so only a blocked pool is scanned again, and its last scan had no leader: every
    candidate's Delta was >= 0 (the fold replaces only below ``bestc - 1e-12|bestc|`` from ``bestc = 0``).
    Its candidates still open keep their states, hence their Deltas, and still cannot lead; any candidate
    it gained is a pool made later, whose id exceeds every id at that scan and so comes after them in the
    id-ordered fold. So a blocked pool keeps only the largest pool id at its last scan and scores only
    candidates above it: the same selection as a full scan.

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
    rows = {l: rows_of(m) for l, m in members.items()}
    first = {l: int(m.min()) for l, m in members.items()}
    next_id = max(members) + 1
    blocked = set()
    seen = {}       # blocked pool -> the largest pool id when it was last scanned
    arena = _MappedArena(state_dir) if state_dir is not None else None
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
        last = seen.get(a)
        todo = cands if last is None else [c for c in cands if c > last]
        best, bestc = None, 0.0
        if todo and scorer is None:
            vals = delta_batch(state[a], [state[c] for c in todo])
            n_evals += len(todo)
            for c, ch in zip(todo, vals):
                ch = float(ch)
                if ch < bestc - 1e-12 * abs(bestc):
                    best, bestc = c, ch
        elif todo:
            # Bounds first; exact Deltas only for the candidates that can change the selection (_needs_exact).
            ca = np.asarray(todo, np.int64)
            lo_, up_ = scorer.bounds_ids(a, state[a], ca, state)
            n_bounds += len(ca)
            exact_vals = np.full(len(ca), np.nan)
            need, skip = _needs_exact(lo_, up_, np.zeros(len(ca), bool))
            idx = np.flatnonzero(need)
            if len(idx):
                exact_vals[idx] = scorer.exact(state[a], [state[todo[i]] for i in idx])
                n_evals += len(idx)
            for i in np.flatnonzero(~skip):   # the reference fold over the candidates that can matter
                ch = exact_vals[i]
                if ch < bestc - 1e-12 * abs(bestc):
                    best, bestc = todo[i], ch
        if best is None:
            seen[a] = next_id - 1
        if best is None:
            blocked.add(a); continue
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



def _quantile_value(model, st, tau):
    """The grid value of a pool's tau-quantile: its first point with reference CDF >= tau (+inf for a pool
    without rows or mass: it sorts last, and its Delta is 0, so it never merges)."""
    if st[0] == 0 or not len(st[2]) or not st[2 if model.dense else 3][-1] > 0:
        return float("inf")
    if model.dense:
        F = st[2] / st[2][-1]
        return float(model.grid[min(int(np.searchsorted(F, tau, side="left")), len(F) - 1)])
    return float(model.grid[own_quantile(model, st, tau)[0]])


def _location_chains(nbrs, n_tasks):
    """Each location's tasks in lag order, from the same-location adjacent-lag links of ``LagNeighbours``
    (a location with a missing lag gives two chains: no structural link crosses the gap)."""
    parent = np.arange(n_tasks)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for u in range(n_tasks):
        for v in nbrs.adjacent[u]:
            ru, rv = find(u), find(int(v))
            if ru != rv:
                parent[max(ru, rv)] = min(ru, rv)
    chains = {}
    for u in range(n_tasks):
        chains.setdefault(find(u), []).append(u)
    return [sorted(c, key=lambda u: nbrs.group[u]) for c in chains.values() if len(c) > 1]


TIE_SLACK = 1e-12  # relative slack of the tolerance's tests, so rounding never splits pools the rule merges


def task_row_clusters(tasks, rows, case_days, block_days):
    """Every task's rows' clusters for the tolerance's standard error, concatenated in task order (the
    order of the rows in ``ExactPinballRisk``): location code << 21 | reference day // ``block_days``."""
    codes = {}
    out = [np.asarray(case_days[r], np.int64) // int(block_days) + (np.int64(codes.setdefault(geo, len(codes))) << 21)
           for (geo, _), r in zip(tasks, rows)]
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def _pool_rows(model, members):
    """Positions of a pool's rows in the concatenated task rows of ``model``."""
    lens = model._ys_len[members]
    starts = model._offset[members]
    return np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(int(lens.sum()))


def delta_evidence(model, clusters, members_a, members_b, xa, xb, xm, tau):
    """What the rows of A and B say about Delta, from each row's pinball loss at the merged pool's
    tau-quantile ``xm`` minus that at its own pool's (``xa`` or ``xb``), the quantiles held fixed:
    ``(se, indistinguishable)``. ``se`` is the cluster-robust standard error of Delta (rows sharing a
    cluster code are summed before squaring; 0 when it cannot be estimated). ``indistinguishable`` is True
    when the merge changes no row's loss (every difference 0 up to rounding): the rows give no evidence
    against the merge at this tau, and a Delta > 0 comes from the credibility shrinkage alone."""
    if not (np.isfinite(xa) and np.isfinite(xb) and np.isfinite(xm)):
        return 0.0, False
    ra, rb = _pool_rows(model, members_a), _pool_rows(model, members_b)
    ya, yb = model.grid[model._pos_all[ra]], model.grid[model._pos_all[rb]]

    def rho(u):
        return u * (tau - (u < 0))
    d = np.r_[rho(ya - xm) - rho(ya - xa), rho(yb - xm) - rho(yb - xb)]
    if not len(d):
        return 0.0, False
    scale = max(1.0, float(np.abs(np.r_[ya, yb, xa, xb, xm]).max()))
    indistinguishable = bool(np.all(np.abs(d) <= TIE_SLACK * scale))
    if len(d) < 2:
        return 0.0, indistinguishable
    _, inv = np.unique(np.r_[clusters[ra], clusters[rb]], return_inverse=True)
    S = np.bincount(inv, weights=d - d.mean())
    if len(S) < 2:
        return 0.0, indistinguishable
    return float(np.sqrt((S * S).sum() * len(S) / (len(S) - 1)) / len(d)), indistinguishable


def sweep_merge(labels, nbrs, model, tau, initial_states=None, tolerance=None):
    """Experimental stage 2 (``AUTODELPHIRF_STAGE2_SEARCH=sweep``): different pools from the greedy merge.

    1. Per lag group, in lag order: the current pools holding a task of the group, ordered by their
       tau-quantile; a stack scan merges the top two pools while their Delta is < 0 (then the merged pool
       meets the one below it).
    2. Per location, its pools in lag order (the same-location adjacent-lag links of ``N_0``): the same
       stack scan, so pools at neighbouring lags of a location can merge.
    Each pass evaluates O(pools) Deltas instead of the greedy's rescans of every pool sharing a lag.
    ``tolerance`` (experimental, ``AUTODELPHIRF_STAGE2_TOLERANCE``): ``(z, row clusters)``; a pair also
    merges when ``0 <= Delta <= z * SE(Delta)`` (a tie, Delta = 0 up to rounding, included) or when the
    merge changes no row's loss (``delta_evidence``). None or z = 0: Delta < 0 only.
    Returns pools relabelled in order of each pool's first task, and merge statistics."""
    owner = np.asarray(labels, int).copy()
    members = _members_by_label(owner)
    state = {l: (initial_states[l] if initial_states is not None else model.init_state(m)) for l, m in members.items()}
    quantile = {}
    next_id = max(members) + 1
    n_merges = n_evals = n_tolerated = n_ties = n_indistinguishable = 0
    z, clusters = tolerance if tolerance is not None else (0.0, None)

    def q(l):
        if l not in quantile:
            quantile[l] = _quantile_value(model, state[l], tau)
        return quantile[l]

    def scan(sequence):
        nonlocal next_id, n_merges, n_evals, n_tolerated, n_ties, n_indistinguishable
        stack = []
        for p in sequence:
            if p not in members:
                continue
            stack.append(p)
            while len(stack) >= 2:
                a, b = stack[-2], stack[-1]
                n_evals += 1
                delta = float(exact_delta_batch(model, state[a], [state[b]], tau)[0])
                merged = None
                if not delta < 0:
                    # Tolerance: merge unless the rows show that splitting is significantly better.
                    #   tie: Delta = 0 up to rounding (no SE needed);
                    #   Delta <= z SE(Delta);
                    #   the merge changes no row's loss (a Delta > 0 is then the credibility shrinkage's
                    #   alone, and SE = 0).
                    # Pools without rows never merge, as in the plain sweep.
                    if not z > 0 or state[a][0] == 0 or state[b][0] == 0:
                        break
                    merged = model.merge_state(state[a], state[b])
                    slack = TIE_SLACK * max(abs(exact_own_risk(model, state[a], tau)),
                                            abs(exact_own_risk(model, state[b], tau)))
                    if delta <= slack:
                        n_ties += 1
                    else:
                        se, indistinguishable = delta_evidence(model, clusters, members[a], members[b], q(a), q(b),
                                                               _quantile_value(model, merged, tau), tau)
                        if delta <= z * se + slack:
                            n_tolerated += 1
                        elif indistinguishable:
                            n_indistinguishable += 1
                        else:
                            break
                new = next_id; next_id += 1
                m = np.sort(np.r_[members.pop(a), members.pop(b)])
                members[new] = m; owner[m] = new
                sa, sb = state.pop(a), state.pop(b)
                state[new] = merged if merged is not None else model.merge_state(sa, sb)
                quantile.pop(a, None); quantile.pop(b, None)
                stack[-2:] = [new]; n_merges += 1

    for tasks in nbrs.members:
        scan(sorted(set(owner[tasks].tolist()), key=lambda l: (q(l), l)))
    for chain in _location_chains(nbrs, len(owner)):
        scan(list(dict.fromkeys(owner[chain].tolist())))
    out = np.zeros(len(owner), int)
    for k, l in enumerate(sorted(members, key=lambda l: members[l].min())):
        out[members[l]] = k
    stats = {"merges": n_merges, "pair_evaluations": n_evals}
    if z > 0:  # merges with Delta >= 0, by the test that allowed them
        stats.update(tie_merges=n_ties, tolerated_merges=n_tolerated, indistinguishable_merges=n_indistinguishable)
    return out, stats


_JOB = None  # (labels, nbrs, rows_of, model, initial states, initiator, mapped files, row clusters) shared with forked workers


def _warm_compiled_scoring():
    """``shared.bv_pinball.warm_compiled_scoring`` with this backend's ``ExactPinballRisk``."""
    warm_compiled_scoring(ExactPinballRisk)


def _one_quantile(tau):
    labels, nbrs, rows_of, model, initial_states, initiator, (state_dir, _mapped), row_clusters = _JOB
    started = perf_counter()
    search, z = stage2_search(), stage2_tolerance()
    if search == "sweep":
        lag_nbrs = _lag_neighbours(nbrs)    # built from explicit lists and lag groups in quantile_adaptive_partitions
        if lag_nbrs is None:
            raise ValueError("AUTODELPHIRF_STAGE2_SEARCH=sweep with explicit neighbour lists needs each task's lag "
                             "group (quantile_adaptive_partitions(..., groups=...))")
        if z > 0 and row_clusters is None:
            raise ValueError("AUTODELPHIRF_STAGE2_TOLERANCE needs the tasks' row clusters (the case reference dates)")
        out, stats = sweep_merge(labels, lag_nbrs, model, tau, initial_states,
                                 tolerance=(z, row_clusters) if z > 0 else None)
    else:
        if z > 0:
            raise ValueError("AUTODELPHIRF_STAGE2_TOLERANCE needs AUTODELPHIRF_STAGE2_SEARCH=sweep")
        prune = PRUNE_NONNEGATIVE or stage2_prune()     # stage2_prune: county mode or the environment
        scorer = BoundScorer(model, tau) if (prune and getattr(model, "numba", False)) else None
        out, stats = greedy_merge(labels, nbrs, rows_of,
                                  lambda sa, scs: exact_delta_batch(model, sa, scs, tau),
                                  model.merge_state, model.init_state, initial_states=initial_states, scorer=scorer,
                                  initiator=initiator, state_dir=state_dir)
    # Timing and memory for the progress line (``shared.plan``), returned beside the deterministic stats.
    return out, stats, {"seconds": perf_counter() - started, "peak_memory_gb": peak_memory_gb()}


def quantile_adaptive_partitions(labels, ys, nbrs, kappa, *, taus=QUANTILE_LEVELS, workers: int = 1,
                                 initiator=None, row_clusters=None, groups=None):
    """One partition per quantile level, each grown from the stage-1 ``labels`` by the greedy merge, or by
    the experimental sweep (``AUTODELPHIRF_STAGE2_SEARCH=sweep``, ``sweep_merge``).

    ``initiator``: opt-in selective Stage 2, ``(task_episodes, I*)`` (see ``greedy_merge``); None (default):
    the reference rule. ``row_clusters``: every row's cluster (``task_row_clusters``), used only by the
    experimental tolerance (``AUTODELPHIRF_STAGE2_TOLERANCE``). ``groups``: each task's lag group, which the
    sweep needs only when ``nbrs`` are explicit lists (``_sweep_neighbours``).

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
    setup_started = perf_counter()
    directory = stage2_state_dir()
    mapped = None
    if directory is not None and not model.dense:
        initial_states, mapped = _mapped_initial_states(model, _members_by_label(labels), directory)
    else:
        initial_states = {l: model.init_state(m) for l, m in _members_by_label(labels).items()}
    setup_seconds = perf_counter() - setup_started
    if stage2_search() == "sweep":    # the sweep scans lag groups: LagNeighbours, also from explicit lists
        nbrs = _sweep_neighbours(nbrs, groups) or nbrs
    _JOB = (labels, nbrs, lambda m: int(n[m].sum()), model, initial_states, initiator,
            (directory if mapped is not None else None, mapped), row_clusters)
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
    STAGE2_TIMINGS.clear()
    STAGE2_TIMINGS.update(setup_seconds=setup_seconds,
                          quantiles={float(t): timing for t, (_, _, timing) in zip(taus, results)})
    return {float(t): (out, stats) for t, (out, stats, _) in zip(taus, results)}


__all__ = ["QUANTILE_LEVELS", "ExactPinballRisk", "quantile_adaptive_partitions", "cdf_credibility", "round_targets",
           "exact_delta_batch", "greedy_merge", "pooled_kappa", "revision_targets"]
