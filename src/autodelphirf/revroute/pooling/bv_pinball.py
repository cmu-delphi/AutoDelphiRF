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

import multiprocessing as mp

import numpy as np
import pandas as pd

#: Quantile levels with their own partition.
QUANTILE_LEVELS = (0.01, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.99)


# ------------------------------------------------------------------------------------- revision targets
def revision_targets(training: pd.DataFrame, target_lag: int, prototypes, *, target_column: str,
                     value_column: str, train_genuine_events_only: bool = True) -> list[np.ndarray]:
    """Each task's remaining revisions ``target - provisional`` on the working scale.

    The case table is built exactly as in ``build_task_geometry``, so ``prototypes.rows`` (positions
    into that table) select each task's training rows.
    """
    cases = training[training.lag < int(target_lag)].copy()
    if train_genuine_events_only and "genuine_event" in cases:
        cases = cases[cases.genuine_event.fillna(False).astype(bool)]
    cases = cases.dropna(subset=[value_column, target_column]).drop_duplicates(
        ["geo_value", "reference_date", "lag"], keep="last").reset_index(drop=True)
    y = (cases[target_column] - cases[value_column]).to_numpy(float)
    return [y[rows] for rows in prototypes.rows]


# ------------------------------------------------------------------------------- credibility kappa
def cdf_credibility(ys, nbrs, block=None, max_cells=500_000):
    """Within-task and between-task CDF variability of one origin.

    ``W = int sigma_w^2(y) dy`` with ``sigma_w^2(y)`` the pooled within-task Bernoulli variance of the
    empirical CDFs (tasks with >= 2 rows), and ``H_raw = int H^2_raw(y) dy`` with ``H^2_raw(y)`` the
    inverse-noise-weighted squared difference between each task's empirical CDF and that of its
    neighbours' rows, minus its sampling noise (not truncated per threshold). Integrals are exact for the
    step CDFs over the origin's grid of distinct revision values. The grid is processed in column blocks,
    so memory is bounded by tasks x block; the result does not depend on the block size.
    Returns ``(kappa, info)`` with ``kappa = W / max(0, H_raw)`` for this origin alone.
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
    sigma2 = np.empty(G); H2raw = np.empty(G)
    for c0, c1 in bounds:
        g = grid[c0:c1]
        lo = np.searchsorted(pos, c0, side="left"); hi = np.searchsorted(pos, c0 + len(g), side="left")
        base = np.bincount(task_of[:lo], minlength=U).astype(float)
        hist = np.zeros((U, len(g)))
        np.add.at(hist, (task_of[lo:hi], pos[lo:hi] - c0), 1.0)
        C = base[:, None] + np.cumsum(hist, axis=1)
        Cref = A @ C
        with np.errstate(invalid="ignore", divide="ignore"):
            F = C / n[:, None]
            Fref = Cref / N[:, None]
        if two.any():
            sigma2[c0:c0 + len(g)] = (n_two * F[two] * (1 - F[two])).sum(axis=0) / den_two
        else:
            sigma2[c0:c0 + len(g)] = np.nan
        d2 = (F[ok] - Fref[ok]) ** 2
        H2raw[c0:c0 + len(g)] = (w[:, None] * (d2 - sigma2[c0:c0 + len(g)][None, :] * v[:, None])
                                 ).sum(axis=0) / wsum
    W = float((sigma2[:-1] * dy).sum()); H_raw = float((H2raw[:-1] * dy).sum())
    H = max(0.0, H_raw)
    kappa = W / H if H > 0 and np.isfinite(W) else np.inf
    return kappa, {"W": W, "H_raw": H_raw, "H": H, "kappa": float(kappa), "grid": G,
                   "tasks_used": int(ok.sum())}


def pooled_kappa(history):
    """``kappa`` from ``[(W, H_raw), ...]`` of the origins in the window, in calendar order: both sums,
    then one truncation. ``inf`` (full borrowing) when the pooled heterogeneity is not positive."""
    Wsum, Hsum = sum(x for x, _ in history), max(0.0, sum(y for _, y in history))
    return Wsum / Hsum if Hsum > 0 else np.inf


# --------------------------------------------------------------------------------- exact-risk model
class ExactPinballRisk:
    """Shrunk task references on one grid, and the exact expected pinball risk of pool quantiles.

    References are weight vectors on the sorted distinct revision values of the origin. A pool's
    reference is the row-weighted sum of its tasks' vectors, so merging is a vector addition and the CDF
    and pinball risk come from cumulative sums. Pool state: ``(n_P, weights, cumsum w, cumsum w x, cache)``.
    """

    def __init__(self, ys, nbrs, kappa, tail=1e-12):
        from scipy.special import betainc, betaincinv
        self._betainc, self._betaincinv, self.tail = betainc, betaincinv, tail
        self._bound_cache = {}
        n = np.array([len(y) for y in ys]); self.n = n
        allrows = np.concatenate([y for y in ys if len(y)]) if any(len(y) for y in ys) else np.zeros(1)
        self.grid = np.unique(allrows)
        G = len(self.grid)
        pos = [np.searchsorted(self.grid, y) for y in ys]
        self.task_w = []  # sparse (index, weight) per task, weights summing to 1
        for u, y in enumerate(ys):
            nb = [v for v in nbrs[u] if v != u and len(ys[v])]
            m = sum(len(ys[v]) for v in nb)
            lam = 1.0 if (m == 0 or kappa == 0) else (len(y) / (len(y) + kappa) if len(y) else 0.0)
            idx, wt = [], []
            if len(y) and lam > 0:
                idx.append(pos[u]); wt.append(np.full(len(y), lam / len(y)))
            if m and lam < 1:
                for v in nb:
                    idx.append(pos[v]); wt.append(np.full(len(ys[v]), (1 - lam) / m))
            if idx:
                i = np.concatenate(idx); w_ = np.concatenate(wt)
                ui, inv = np.unique(i, return_inverse=True)
                self.task_w.append((ui, np.bincount(inv, weights=w_)))
            else:
                self.task_w.append((np.zeros(0, int), np.zeros(0)))
        self.G = G

    def _finish(self, nP, w):
        cw = np.cumsum(w); cwx = np.cumsum(w * self.grid)
        return (nP, w, cw, cwx, {})

    def init_state(self, members):
        nP = int(self.n[members].sum())
        w = np.zeros(self.G)
        for i in members:
            if self.n[i]:
                ui, wt = self.task_w[i]; np.add.at(w, ui, wt * self.n[i] / nP)
        return self._finish(nP, w)

    def merge_state(self, sa, sb):
        nP = sa[0] + sb[0]
        return self._finish(nP, sa[1] * (sa[0] / nP) + sb[1] * (sb[0] / nP))

    def _bounds(self, a, b):
        """CDF levels holding all but 2 * tail of the order statistic's mass; cached per (a, b)."""
        key = (a, b)
        if key not in self._bound_cache:
            self._bound_cache[key] = (self._betaincinv(a, b, self.tail),
                                      self._betaincinv(a, b, 1 - self.tail))
        return self._bound_cache[key]


def _support(st):
    """Grid indices where a pool's reference has mass (cached in the state's dict)."""
    d = st[4]
    if "_supp" not in d:
        d["_supp"] = np.flatnonzero(st[1] > 0)
    return d["_supp"]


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
    x = model.grid[j]; cw, cwx = st[2], st[3]
    below_w = np.where(j > 0, cw[np.maximum(j - 1, 0)], 0.0)
    below_wx = np.where(j > 0, cwx[np.maximum(j - 1, 0)], 0.0)
    return tau * (cwx[-1] - x * cw[-1]) - (below_wx - x * below_w)


def exact_own_risk(model, st, tau):
    """Expected risk of a pool's own quantile estimate, ``R^_P(P)`` (cached in the state)."""
    key = ("own", tau)
    if key not in st[4]:
        supp = _support(st)
        F = st[2][supp] / st[2][-1]
        i0, i1, mass = _law_on(model, F, st[0], tau)
        j = supp[i0:i1]
        st[4][key] = float((_risk_at(model, st, j, tau) / st[2][-1] * mass).sum())
    return st[4][key]


def exact_delta_batch(model, sa, scs, tau):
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
    ownA = exact_own_risk(model, sa, tau)
    for r, c in enumerate(idx):
        if ends[r] == starts[r]:
            ra = rb = 0.0
        else:
            ra = float(termA[starts[r]:ends[r]].sum()); rb = float(termC[starts[r]:ends[r]].sum())
        out[c] = pa[r] * (ra - ownA) + pb[r] * (rb - exact_own_risk(model, scs[c], tau))
    return out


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
    while True:
        open_ = [l for l in members if l not in blocked]
        if not open_:
            break
        a = min(open_, key=lambda l: (rows[l], first[l]))
        cands = sorted(set(owner[np.concatenate([nbrs[i] for i in members[a]])].tolist()) - {a}) \
            if any(len(nbrs[i]) for i in members[a]) else []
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
        affected = set(owner[np.concatenate([nbrs[i] for i in m])].tolist()) if len(m) else set()
        blocked -= affected
        n_merges += 1
    out = np.zeros(len(owner), int)
    for k, l in enumerate(sorted(members, key=lambda l: first[l])):
        out[members[l]] = k
    return out, {"merges": n_merges, "pair_evaluations": n_evals}


_JOB = None  # (labels, nbrs, rows_of, model) shared with forked workers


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
    _JOB = (np.asarray(labels, int), nbrs, lambda m: int(n[m].sum()), model)
    try:
        if workers > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(min(int(workers), len(taus))) as pool:
                results = pool.map(_one_quantile, list(taus))
        else:
            results = [_one_quantile(t) for t in taus]
    finally:
        _JOB = None
    return {float(t): r for t, r in zip(taus, results)}


__all__ = ["QUANTILE_LEVELS", "ExactPinballRisk", "quantile_adaptive_partitions", "cdf_credibility",
           "exact_delta_batch", "greedy_merge", "pooled_kappa", "revision_targets"]
