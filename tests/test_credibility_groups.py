"""cdf_credibility with lag groups gives the same W, H_raw and kappa as the sparse product."""
import numpy as np
import pytest

from autodelphirf.revroute.pooling.bv_pinball import cdf_credibility


def structural(n_geo, lags, rng, drop=0.3):
    """Tasks (geo, lag) with RevRoute's structural neighbours: same lag elsewhere, adjacent lags here."""
    tasks = [(g, l) for g in range(n_geo) for l in lags if rng.random() > drop]
    index = {t: i for i, t in enumerate(tasks)}
    order = sorted({l for _, l in tasks})
    nbrs = []
    for g, l in tasks:
        same = [index[t] for t in tasks if t[1] == l and t[0] != g]
        k = order.index(l)
        adj = [index[(g, order[k + s])] for s in (-1, 1) if 0 <= k + s < len(order) and (g, order[k + s]) in index]
        nbrs.append(np.array(same + adj, int))
    return tasks, nbrs


@pytest.mark.parametrize("seed", range(12))
def test_grouped_neighbour_counts_are_identical(seed):
    rng = np.random.default_rng(seed)
    tasks, nbrs = structural(int(rng.integers(2, 12)), sorted(rng.choice(30, int(rng.integers(2, 8)), replace=False)), rng)
    ys = [np.round(rng.normal(size=int(rng.integers(0, 9))), int(rng.integers(0, 3))) for _ in tasks]
    if not any(len(y) for y in ys):
        ys[0] = np.array([0.0, 1.0])
    lags = np.array([l for _, l in tasks])
    for block in (None, 2, 5):
        a = cdf_credibility(ys, nbrs, block=block)
        b = cdf_credibility(ys, nbrs, block=block, groups=lags)
        assert (a[0] == b[0]) or (np.isnan(a[0]) and np.isnan(b[0]))
        for key in ("W", "H_raw", "H", "kappa", "grid", "tasks_used", "within_df", "estimable"):
            x, y = a[1][key], b[1][key]
            assert x == y or (isinstance(x, float) and np.isnan(x) and np.isnan(y))


def test_groups_without_the_structure_fall_back_to_the_sparse_product():
    ys = [np.array([0.0, 1.0]), np.array([1.0]), np.array([2.0, 0.5])]
    nbrs = [np.array([1]), np.array([0]), np.array([0])]  # task 2 is not linked to every group member
    groups = np.array([7, 7, 7])
    assert cdf_credibility(ys, nbrs, groups=groups) == cdf_credibility(ys, nbrs)
