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

import heapq
import multiprocessing as mp

import numpy as np
import pandas as pd

# Shared with the compact backend (``shared.bv_pinball``); re-exported here for the reference API.
from .shared.bv_pinball import (NUMBA_SUGGEST_TASKS, QUANTILE_LEVELS, _delta_batch_dense,  # noqa: F401
                              warm_compiled_scoring,
                              _exact_delta_batch_numpy, _law_on, _own_risk_dense, _risk_at,
                              _risk_at_dense, _running, _suggest_numba, _support_dense,
                              exact_delta_batch, exact_own_risk, pooled_kappa, revision_targets,
                              round_targets)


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
    lens = np.array([sum(1 for v in nbrs[u] if v != u) for u in range(U)])
    rows_ = np.repeat(np.arange(U), lens)
    cols_ = np.fromiter((int(v) for u in range(U) for v in nbrs[u] if v != u), dtype=np.int64,
                        count=int(lens.sum()))
    A = sparse.csr_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(U, U))
    N = A @ n
    group_split = None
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
        self.task_w = []  # sparse (index, weight) per task, weights summing to 1
        for u, y in enumerate(ys):
            nb = np.asarray(nbrs[u], np.int64)
            nb = nb[(nb != u) & (n[nb] > 0)] if len(nb) else nb
            m = int(n[nb].sum())
            lam = 1.0 if (m == 0 or kappa == 0) else (len(y) / (len(y) + kappa) if len(y) else 0.0)
            # Own rows first, then each neighbour's rows in neighbour order, with the same weights
            # as one np.full per neighbour: bincount adds them in this input order.
            idx, wt = [], []
            if len(y) and lam > 0:
                idx.append(pos_all[offset[u]:offset[u + 1]]); wt.append(np.full(len(y), lam / len(y)))
            if m and lam < 1:
                lens = n[nb]
                starts = np.repeat(offset[nb] - np.r_[0, np.cumsum(lens)[:-1]], lens)
                idx.append(pos_all[starts + np.arange(m)]); wt.append(np.full(m, (1 - lam) / m))
            if idx:
                i = np.concatenate(idx); w_ = np.concatenate(wt)
                ui, inv = np.unique(i, return_inverse=True)
                self.task_w.append((ui, np.bincount(inv, weights=w_)))
            else:
                self.task_w.append((np.zeros(0, int), np.zeros(0)))
        self.G = G
        if representation == "auto":
            representation = "dense" if len(ys) * G * 24 <= dense_bytes else "sparse"
        if representation not in ("dense", "sparse"):
            raise ValueError(f"representation must be 'auto', 'dense' or 'sparse', got {representation!r}")
        self.dense = representation == "dense"
        # Optional compiled scoring of sparse states (identical values; see _merge_kernels).
        from .shared import _merge_kernels
        self.numba = (not self.dense) and _merge_kernels.AVAILABLE and (numba is None or bool(numba))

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
                    ui, wt = self.task_w[i]; np.add.at(w, ui, wt * self.n[i] / nP)
            return self._finish_dense(nP, w)
        parts = [(self.task_w[i][0], self.task_w[i][1] * self.n[i] / nP) for i in members if self.n[i]]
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


# ------------------------------------------------------------------------------------------ greedy
def greedy_merge(labels, nbrs, rows_of, delta_batch, merge_state, init_state):
    """Greedy stage 2 for one quantile, starting from ``labels``.

    Each step's uncached candidates are scored in one ``delta_batch(state_a, [states])`` call. Pair
    values are cached by (pool id, pool id); pool ids are never reused. Returns relabelled pools (in
    order of each pool's first task) and merge statistics.
    """
    owner = np.asarray(labels, int).copy()
    members = {int(l): np.flatnonzero(owner == l) for l in np.unique(owner)}
    state = {l: init_state(m) for l, m in members.items()}
    rows = {l: rows_of(m) for l, m in members.items()}
    first = {l: int(m.min()) for l, m in members.items()}
    next_id = max(members) + 1
    cache, blocked = {}, set()
    n_merges = n_evals = 0
    # The open pool with the fewest rows (ties: earliest first task) from a min-heap with lazy deletion.
    # The key (rows, first) is unique per pool (first tasks differ), so this is the pool that min() over
    # all open pools picks. Entries of merged or blocked pools are skipped; unblocked pools are pushed again.
    heap = [(rows[l], first[l], l) for l in members]
    heapq.heapify(heap)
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
    while True:
        while heap and (heap[0][2] not in members or heap[0][2] in blocked):
            heapq.heappop(heap)
        if not heap:
            break
        a = heap[0][2]
        cands = sorted(out_[a])
        todo = [c for c in cands if ((a, c) if a < c else (c, a)) not in cache]
        if todo:
            vals = delta_batch(state[a], [state[c] for c in todo])
            for c, v in zip(todo, vals):
                cache[(a, c) if a < c else (c, a)] = float(v)
            n_evals += len(todo)
        best, bestc = None, 0.0
        for c in cands:
            ch = cache[(a, c) if a < c else (c, a)]
            if ch < bestc - 1e-12 * abs(bestc):
                best, bestc = c, ch
        if best is None:
            blocked.add(a); continue
        new = next_id; next_id += 1
        m = np.sort(np.r_[members.pop(a), members.pop(best)])
        members[new] = m; owner[m] = new
        state[new] = merge_state(state.pop(a), state.pop(best))
        rows[new] = rows.pop(a) + rows.pop(best); first[new] = int(m.min())
        first.pop(a); first.pop(best)
        blocked -= {a, best}
        gone = {a, best}
        out_new = (out_.pop(a) | out_.pop(best)) - gone
        in_new = (in_.pop(a) | in_.pop(best)) - gone
        for y in in_new:
            o = out_[y]; o -= gone; o.add(new)
        for z in out_new:
            i_ = in_[z]; i_ -= gone; i_.add(new)
        out_[new] = out_new; in_[new] = in_new
        # The owners of the merged tasks' neighbours: out_new, plus the new pool itself when a task
        # neighbours another merged task (it is not blocked, so that makes no difference below).
        affected = out_new
        for l in affected & blocked:  # unblocked: open again
            heapq.heappush(heap, (rows[l], first[l], l))
        blocked -= affected
        heapq.heappush(heap, (rows[new], first[new], new))
        n_merges += 1
    out = np.zeros(len(owner), int)
    for k, l in enumerate(sorted(members, key=lambda l: first[l])):
        out[members[l]] = k
    return out, {"merges": n_merges, "pair_evaluations": n_evals}


_JOB = None  # (labels, nbrs, rows_of, model) shared with forked workers


def _warm_compiled_scoring():
    """``shared.bv_pinball.warm_compiled_scoring`` with this backend's ``ExactPinballRisk``."""
    warm_compiled_scoring(ExactPinballRisk)


def _one_quantile(tau):
    labels, nbrs, rows_of, model = _JOB
    return greedy_merge(labels, nbrs, rows_of,
                        lambda sa, scs: exact_delta_batch(model, sa, scs, tau),
                        model.merge_state, model.init_state)


def quantile_adaptive_partitions(labels, ys, nbrs, kappa, *, taus=QUANTILE_LEVELS, workers: int = 1):
    """One partition per quantile level, each grown greedily from the stage-1 ``labels``.

    ``workers`` > 1 runs the quantiles in that many forked processes (where ``fork`` is available);
    each quantile's result does not depend on it.
    """
    global _JOB
    n = np.array([len(y) for y in ys])
    model = ExactPinballRisk(ys, nbrs, kappa)
    _suggest_numba(model, len(ys))
    _JOB = (np.asarray(labels, int), nbrs, lambda m: int(n[m].sum()), model)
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
