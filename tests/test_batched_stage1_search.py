"""The batched stage-1 search reproduces the per-pair calibration, searches and pools exactly."""
import numpy as np
import pytest

from autodelphirf.revroute.pooling import clustering as cl


def random_geometry(seed, n_geo, lags, target_lag=40, levels=None, nan_share=0.0, drop_share=0.3):
    """Tasks (geo, lag) sorted, with locations missing some lags (so some have no centre)."""
    rng = np.random.default_rng(seed)
    tasks = sorted((f"g{g:03d}", int(lag)) for g in range(n_geo) for lag in lags
                   if rng.random() > drop_share)
    tasks = tasks or [("g000", int(lags[0]))]

    def draw(size):
        x = rng.normal(size=size)
        if levels:  # few distinct values: many exactly tied distances
            x = np.round(x * levels) / levels
        if nan_share:
            x[rng.random(size) < nan_share] = np.nan
        return x

    profiles = draw(len(tasks)).reshape(-1, 1)
    trajectories = [draw(target_lag - lag) for _, lag in tasks]
    stages = draw(len(tasks))
    return lambda: cl.SparseTaskGeometry(tasks, profiles, trajectories, stages)


def per_pair(make):
    g = make()
    scales, nearest, members = cl.calibrate_sparse_scales(g)
    if not len(nearest):
        return g, scales, nearest, members, 0., {}
    threshold = cl.nearest_neighbor_threshold(nearest)
    for position in range(len(g.tasks)):
        cl.same_location_search(g, position, threshold)
        cl.cross_location_valley_search(g, position, threshold)
    pairs, values = cl._queried_pairs(g)
    keep = np.isfinite(values) & (values <= threshold)
    admissible = {tuple(sorted(p)): v for p, v in zip(pairs[keep].tolist(), values[keep].tolist())}
    return g, scales, nearest, members, threshold, admissible


CASES = [dict(seed=s, n_geo=int(n), lags=lags, levels=lv, nan_share=ns)
         for s, (n, lags, lv, ns) in enumerate([
             (6, [1, 2, 3, 5, 8], None, 0.0), (12, list(range(1, 20, 2)), 3, 0.0),
             (20, [0, 1, 2, 3, 4, 5, 6], 2, 0.0), (9, [2, 4, 6, 9, 13, 20], None, 0.05),
             (15, list(range(1, 30, 3)), 1, 0.02), (3, [5, 6], None, 0.0), (1, [1, 2, 3], None, 0.0),
             (25, [1, 4, 7, 10, 13, 16, 19], 4, 0.0)])]


@pytest.mark.parametrize("case", CASES)
def test_batched_search_matches_the_per_pair_search(case):
    make = random_geometry(**case)
    g, scales, nearest, members, threshold, admissible = per_pair(make)
    b = make()
    scales_b, nearest_b, members_b, threshold_b, pairs_b, values_b = cl.search_admissible_pairs(b)
    assert scales_b == scales
    assert list(members_b) == list(members)
    assert np.array_equal(np.asarray(nearest, float), nearest_b, equal_nan=True)
    assert threshold_b == threshold
    assert {tuple(p): v for p, v in zip(pairs_b.tolist(), values_b.tolist())} == admissible
    if len(nearest):
        expected = cl.coherence_preserving_pools(g, threshold)
        assert np.array_equal(cl.coherence_preserving_pools(b, threshold_b, pairs=pairs_b, values=values_b),
                              expected)


def test_the_returned_geometry_scales_match(monkeypatch):
    make = random_geometry(seed=3, n_geo=8, lags=[1, 2, 4, 8])
    g, scales, *_ = per_pair(make)
    b = make()
    cl.search_admissible_pairs(b)
    assert b.scales == g.scales == scales


def test_an_unknown_search_is_rejected():
    with pytest.raises(ValueError, match="search must be"):
        cl.sparse_task_pooling(None, 10, search="other")


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("workers", [2, 5])
def test_parallel_lag_search_is_identical(case, workers):
    make = random_geometry(**case)
    one = cl.search_admissible_pairs(make())
    many = cl.search_admissible_pairs(make(), workers=workers)
    assert one[0] == many[0] and list(one[2]) == list(many[2]) and one[3] == many[3]
    assert np.array_equal(np.asarray(one[1], float), np.asarray(many[1], float), equal_nan=True)
    assert one[4].tobytes() == many[4].tobytes() and one[5].tobytes() == many[5].tobytes()


@pytest.mark.parametrize("seed", range(20))
def test_first_occurrence_mask_matches_np_unique(seed):
    from autodelphirf.revroute.pooling.shared import _merge_kernels as mk
    if not mk.AVAILABLE:
        pytest.skip("numba is optional and not installed")
    rng = np.random.default_rng(seed)
    n = int(rng.choice([1, 2, 63, 64, 65, 200]))
    m = int(rng.integers(0, 3000))
    a = rng.integers(0, n, m); b = rng.integers(0, n, m)
    lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
    key = lo * n + hi
    _, first = np.unique(key, return_index=True)
    keep = np.flatnonzero(mk.first_occurrence_mask(n, lo, hi))
    assert np.array_equal(keep[np.argsort(key[keep])], first)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("workers", [1, 3])
def test_bitset_stage1_equals_the_pair_arrays_at_zero_threshold(case, workers):
    """With T_NN = 0 (forced here on the same calibration), the bit-matrix search and linkage give the
    pair-array search's pools."""
    if not cl.bitset_stage1_available(10):
        pytest.skip("numba is optional and not installed")
    make = random_geometry(**{**case, "levels": case["levels"] or 1})
    g = make()
    scales, nearest, members, threshold, e0 = cl._calibrate_and_threshold(g)
    if not len(nearest) or len(g.tasks) < 2:
        pytest.skip("no calibration")
    setup = (scales, nearest, members, 0.0, e0)
    found, _ = cl.search_admissible_bits(g, workers=workers, setup=setup)
    _, _, _, _, pairs, values = cl.search_admissible_pairs(make(), workers=workers, setup=setup)
    bits = found[4]
    # the same admissible pairs
    want = np.zeros((len(g.tasks), len(g.tasks)), bool)
    keep = np.isfinite(values) & (values <= 0.0) & (pairs[:, 0] != pairs[:, 1])
    want[pairs[keep, 0], pairs[keep, 1]] = True; want = want | want.T
    got = np.unpackbits(bits.view(np.uint8), axis=1, bitorder="little")[:, :len(g.tasks)].astype(bool)
    assert np.array_equal(got, want)
    expected = cl.coherence_preserving_pools(g, 0.0, pairs=pairs, values=values)
    if bits.any():
        from autodelphirf.revroute.pooling.shared import _merge_kernels as mk
        assert np.array_equal(cl._labels_from_roots(g, mk.bit_linkage_roots(bits)), expected)


def template_geometry(seed, n_geo, lags, target_lag=30, templates=2):
    """Tasks copying one of a few prototypes per lag (and a shared trajectory tail), so many task pairs
    are exactly 0 apart, as at HSA scale."""
    rng = np.random.default_rng(seed)
    tasks = sorted((f"g{g:03d}", int(lag)) for g in range(n_geo) for lag in lags if rng.random() > 0.2)
    base_traj = rng.normal(size=target_lag)
    proto = {lag: [(rng.normal(), rng.normal(), rng.normal()) for _ in range(templates)] for lag in lags}
    pick = {t: int(rng.integers(templates)) for t in tasks}
    profiles = np.array([[proto[l][pick[(g, l)]][0]] for g, l in tasks])
    trajectories = [base_traj[l:] + (0.0 if pick[(g, l)] == 0 else proto[l][pick[(g, l)]][1]) for g, l in tasks]
    stages = np.array([proto[l][pick[(g, l)]][2] for g, l in tasks])
    return lambda: cl.SparseTaskGeometry(tasks, profiles, trajectories, stages)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("workers", [1, 3])
def test_bitset_stage1_on_tied_geometries(seed, workers):
    if not cl.bitset_stage1_available(10):
        pytest.skip("numba is optional and not installed")
    rng = np.random.default_rng(seed)
    make = template_geometry(seed, int(rng.integers(3, 40)), sorted(rng.choice(np.arange(1, 25), 5, replace=False).tolist()),
                             templates=int(rng.integers(1, 4)))
    g = make()
    scales, nearest, members, threshold, e0 = cl._calibrate_and_threshold(g)
    if not len(nearest):
        pytest.skip("no calibration")
    setup = (scales, nearest, members, 0.0, e0)
    found, _ = cl.search_admissible_bits(g, workers=workers, setup=setup)
    _, _, _, _, pairs, values = cl.search_admissible_pairs(make(), workers=workers, setup=setup)
    keep = np.isfinite(values) & (values <= 0.0) & (pairs[:, 0] != pairs[:, 1])
    assert keep.sum() > 0  # the case is not trivial
    want = np.zeros((len(g.tasks), len(g.tasks)), bool)
    want[pairs[keep, 0], pairs[keep, 1]] = True; want = want | want.T
    got = np.unpackbits(found[4].view(np.uint8), axis=1, bitorder="little")[:, :len(g.tasks)].astype(bool)
    assert np.array_equal(got, want)
    from autodelphirf.revroute.pooling.shared import _merge_kernels as mk
    assert np.array_equal(cl._labels_from_roots(g, mk.bit_linkage_roots(found[4])),
                          cl.coherence_preserving_pools(g, 0.0, pairs=pairs, values=values))
