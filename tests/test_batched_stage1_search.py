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
