"""Shared BV-Pinball-Q contract and pure computations of RevRoute's stage 2.

The quantile levels, the revision targets and their rounding, the pooled credibility ``kappa``, and the
exact pinball risks and merge changes (Delta) on both the sparse and the dense representation. Both
backends (``revroute.pooling.bv_pinball`` and ``revroute.pooling.compact.bv_pinball``) score merges with
these functions; each keeps only its own risk model, greedy merge bookkeeping and scheduling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ....core.defaults import parse_genuine_event


#: Quantile levels with their own partition.
QUANTILE_LEVELS = (0.01, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.99)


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
        cases = cases[parse_genuine_event(cases.genuine_event,
                                          source="training genuine_event")]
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


#: Above this many potential tasks, mention the optional compiled kernels once per process. This is
#: deliberately a rough threshold: it changes only when the advice appears, never the pooling path.
NUMBA_SUGGEST_TASKS = 5000


#: Where the last stage 2 in this process spent its time, for the progress line (``shared.plan``):
#: ``setup_seconds`` and, per quantile, ``seconds`` and ``peak_memory_gb``. Written by a backend that
#: measures it (the compact one), kept apart from the partition stats so those stay deterministic.
STAGE2_TIMINGS: dict = {}


def peak_memory_gb() -> float:
    """Peak resident memory of this process in GB (a stage-2 worker measures its own). Reported in
    progress lines only; nothing depends on it."""
    import resource
    import sys
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)  # bytes on macOS, KB on Linux


_SUGGESTED = False


def suggest_numba(tasks, estimated=False):
    """A one-time hint for large pooling problems that would run faster with the optional Numba.

    ``estimated`` marks the locations-by-lags upper bound available before pooling starts. In large
    runs the old Stage 2-only hint arrived after preparation and Stage 1, when it was too late to
    restart cheaply with the optional dependency installed."""
    global _SUGGESTED
    from . import _merge_kernels
    if _SUGGESTED or _merge_kernels.AVAILABLE or tasks < NUMBA_SUGGEST_TASKS:
        return False
    _SUGGESTED = True
    count = (f"up to {tasks:,} potential (location, lag) tasks" if estimated
             else f"{tasks:,} tasks")
    print(f"Note: RevRoute pooling has {count} per origin and Numba acceleration is not available. "
          "Installing the optional dependency (pip install 'autodelphirf[fast]') enables compiled "
          "pooling kernels, with identical pools, and can shorten long runs considerably. If you "
          "set AUTODELPHIRF_NUMBA=0, remove it to enable an existing Numba installation.", flush=True)
    return True


def _suggest_numba(model, tasks):
    """The Stage 2 check: only the sparse representation uses the compiled merge scoring."""
    if not model.dense:
        suggest_numba(tasks)


def warm_compiled_scoring(risk_model):
    """Compile the numba merge-scoring kernels (and run the betainc self-check) in this process, on a
    throwaway two-task model of the backend's ``risk_model`` class (its ``ExactPinballRisk``), so forked workers inherit them instead of each compiling its own. The
    kernels with scipy's function pointer cannot be cached on disk. No effect on any result."""
    ys = [np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.5, 2.5, 3.5])]
    model = risk_model(ys, [np.array([1]), np.array([0])], 1.0, representation="sparse")
    if model.numba:
        a, b = model.init_state(np.array([0])), model.init_state(np.array([1]))
        exact_delta_batch(model, a, [b], 0.5)
