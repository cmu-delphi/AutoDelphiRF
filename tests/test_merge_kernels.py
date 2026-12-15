"""The optional numba merge-scoring kernel gives the numpy reference's scores bit for bit."""
import numpy as np
import pytest

from autodelphirf.revroute.pooling.shared import _merge_kernels as mk
from autodelphirf.revroute.pooling import bv_pinball as bv

pytestmark = pytest.mark.skipif(not mk.AVAILABLE, reason="numba is optional and not installed")


def random_problem(seed):
    rng = np.random.default_rng(seed)
    U = int(rng.integers(4, 60))
    ys = [np.round(rng.normal(size=int(rng.integers(0, 15))) * 3, int(rng.integers(0, 3))) for _ in range(U)]
    ys[0] = np.array([0.0, 1.0]); ys[1] = np.array([0.5])  # at least two tasks with rows
    nbrs = [np.array(sorted(set(rng.choice(U, size=int(rng.integers(0, 6))).tolist()) - {u}), int) for u in range(U)]
    return ys, nbrs, float(rng.choice([0.0, 1.5, 4.45, np.inf]))


@pytest.mark.parametrize("seed", range(25))
def test_kernel_scores_equal_the_numpy_reference(seed):
    ys, nbrs, kappa = random_problem(seed)
    model = bv.ExactPinballRisk(ys, nbrs, kappa, representation="sparse", numba=False)
    rng = np.random.default_rng(100 + seed)
    states = [model.init_state(np.array([u])) for u in range(len(ys))]
    with_rows = [k for k, st in enumerate(states) if st[0] > 0]
    for _ in range(10):  # some merged pools too (the greedy only merges pools with rows)
        i, j = rng.choice(with_rows, 2, replace=False)
        states.append(model.merge_state(states[i], states[j]))
        with_rows.append(len(states) - 1)
    for tau in bv.QUANTILE_LEVELS:
        for _ in range(10):
            a = int(rng.integers(len(states)))
            cands = [states[int(c)] for c in rng.choice(len(states), int(rng.integers(1, 8)))]
            ref = bv._exact_delta_batch_numpy(model, states[a], cands, tau)
            fast = mk.delta_batch_sparse(model, states[a], cands, tau, bv.exact_own_risk)
            assert ref.tobytes() == fast.tobytes()


@pytest.mark.parametrize("seed", range(6))
def test_partitions_with_and_without_numba_are_identical(seed):
    ys, nbrs, kappa = random_problem(seed)
    labels = np.arange(len(ys))
    n = np.array([len(y) for y in ys])
    out = {}
    for flag in (False, True):
        model = bv.ExactPinballRisk(ys, nbrs, kappa, representation="sparse", numba=flag)
        assert model.numba is flag
        bv._JOB = (labels, nbrs, lambda m: int(n[m].sum()), model)
        out[flag] = [bv._one_quantile(t) for t in bv.QUANTILE_LEVELS]
    for (pa, sa), (pb, sb) in zip(out[False], out[True]):
        assert np.array_equal(pa, pb) and sa == sb


def test_pairwise_sum_matches_numpy():
    rng = np.random.default_rng(0)
    for n in list(range(0, 40)) + [127, 128, 129, 255, 256, 1000, 1500]:
        a = rng.normal(size=n) * 10.0 ** rng.integers(-6, 6, size=n)
        assert np.float64(a.sum()).tobytes() == np.float64(0.0 + mk._pairwise(a, 0, n)).tobytes()
    z = np.full(9, -0.0)
    assert np.float64(z.sum()).tobytes() == np.float64(0.0 + mk._pairwise(z, 0, 9)).tobytes()


@pytest.mark.parametrize("bufsize", [8192, 4096, 20000])
def test_long_sums_follow_numpy_buffer_chunks(bufsize):
    """Past the ufunc buffer size numpy sums pairwise per chunk and adds the chunks in order."""
    old = np.getbufsize()
    try:
        np.setbufsize(bufsize)
        rng = np.random.default_rng(bufsize)
        for n in [0, 1, 8191, 8192, 8193, 9907, 16384, 16385, 24577, 50000] + rng.integers(1, 60000, 30).tolist():
            a = rng.normal(size=n) * 10.0 ** rng.uniform(-6, 3, size=n) / 1.7
            assert np.float64(a.sum()).tobytes() == np.float64(mk._numpy_sum(a, 0, n, np.getbufsize())).tobytes()
    finally:
        np.setbufsize(old)


@pytest.mark.parametrize("bufsize", [8192, 4096])
def test_kernel_scores_equal_the_numpy_reference_on_long_windows(bufsize):
    """Few own rows with a wide neighbour reference: windows longer than the buffer size."""
    rng = np.random.default_rng(7)
    ys = [rng.normal(size=3), rng.normal(size=30000), rng.normal(size=2), rng.normal(size=25000), rng.normal(size=4)]
    nbrs = [np.array([1, 3]), np.array([0]), np.array([1, 3]), np.array([2]), np.array([1])]
    old = np.getbufsize()
    try:
        np.setbufsize(bufsize)
        model = bv.ExactPinballRisk(ys, nbrs, 2.0, representation="sparse", numba=False)
        states = [model.init_state(np.array([u])) for u in range(len(ys))]
        states.append(model.merge_state(states[0], states[4]))
        longest = 0
        for tau in bv.QUANTILE_LEVELS:
            for a in (0, 2, 4, 5):
                cands = [states[c] for c in range(len(states)) if c != a]
                ref = bv._exact_delta_batch_numpy(model, states[a], cands, tau)
                fast = mk.delta_batch_sparse(model, states[a], cands, tau, bv.exact_own_risk)
                assert ref.tobytes() == fast.tobytes()
            longest = max(longest, len(states[1][1]))
        assert longest > bufsize
    finally:
        np.setbufsize(old)


def _window_inputs(rng):
    G = int(rng.integers(1, 400))
    def support():
        k = int(rng.integers(0, min(G, 60) + 1))
        idx = np.sort(rng.choice(G, size=k, replace=False)).astype(np.int64)
        w = rng.random(k) * (rng.random(k) < 0.9)  # some zero weights: flat steps
        return idx, np.cumsum(w)
    idxA, cwA = support()
    if not len(idxA):
        idxA, cwA = np.array([int(rng.integers(G))], np.int64), np.array([rng.random() + 0.1])
    cands = [support() for _ in range(int(rng.integers(1, 8)))]
    cands = [(i, w) if len(i) else (np.array([int(rng.integers(G))], np.int64), np.array([0.5])) for i, w in cands]
    m = len(cands)
    nA = int(rng.integers(1, 50)); nb = rng.integers(1, 50, m); n = nA + nb
    pa = nA / n; pb = nb / n
    twA = cwA[-1] if cwA[-1] > 0 else 1.0
    twC = np.array([w[-1] if w[-1] > 0 else 1.0 for _, w in cands])
    denom = pa * twA + pb * twC
    lo = rng.choice([0.0, 1e-300, 0.1, 0.5, 0.9, 1.0, 1.1], m) * rng.choice([1.0, rng.random()], m)
    hi = np.maximum(lo, rng.choice([0.0, 0.3, 0.9, 1.0, 1.5], m))
    offs = np.r_[0, np.cumsum([len(i) for i, _ in cands])].astype(np.int64)
    idxC = np.concatenate([i for i, _ in cands]); cwC = np.concatenate([w for _, w in cands])
    return idxA, cwA, offs, idxC, cwC, pa, pb, denom, lo, hi


@pytest.mark.parametrize("seed", range(40))
def test_binary_search_windows_equal_the_full_union(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        args = _window_inputs(rng)
        cap = len(args[5]) * len(args[0]) + len(args[3])
        outs = []
        idxA, cwA, offs, idxC, cwC, pa, pb, denom, lo, hi = args
        idxC = np.ascontiguousarray(idxC, np.int64); cwC = np.ascontiguousarray(cwC, np.float64)
        # the binary-search windows read each candidate's arrays in place: their addresses and lengths
        views = (idxA, cwA, idxC.ctypes.data + 8 * offs[:-1], cwC.ctypes.data + 8 * offs[:-1],
                 np.diff(offs), pa, pb, denom, lo, hi)
        for f, f_args in ((mk._windows, args), (mk._windows_bsearch_views, views)):
            cols = np.full(cap, -7, np.int64); F = np.full(cap, -7.0); cand = np.full(cap, -7, np.int64)
            Fprev = np.full(len(args[5]), -7.0)
            used = f(*f_args, cols, F, cand, Fprev)
            outs.append((cols[:used].tobytes(), F[:used].tobytes(), cand[:used].tobytes()))
            # Fprev only matters for candidates with window points
            has = np.zeros(len(args[5]), bool); has[cand[:used]] = True
            outs[-1] += (Fprev[has].tobytes(),)
        assert outs[0] == outs[1]
