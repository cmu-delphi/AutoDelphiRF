"""ExactPinballRisk's task reference weights match the per-neighbour construction exactly."""
import numpy as np
import pytest

from autodelphirf.revroute.pooling.bv_pinball import ExactPinballRisk


def per_neighbour_weights(ys, nbrs, kappa):
    """The previous construction: one array per neighbour, concatenated, then bincount."""
    allrows = np.concatenate([y for y in ys if len(y)])
    grid = np.unique(allrows)
    pos = [np.searchsorted(grid, y) for y in ys]
    out = []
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
            out.append((ui, np.bincount(inv, weights=w_)))
        else:
            out.append((np.zeros(0, int), np.zeros(0)))
    return grid, out


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("kappa", [0.0, 0.7, 4.45, np.inf])
def test_reference_weights_are_identical(seed, kappa):
    rng = np.random.default_rng(seed)
    U = int(rng.integers(1, 40))
    ys = [np.round(rng.normal(size=int(rng.integers(0, 12))), int(rng.integers(0, 3))) for _ in range(U)]
    if not any(len(y) for y in ys):
        ys[0] = np.array([0.0])
    nbrs = [rng.choice(U, size=int(rng.integers(0, U + 1)), replace=False) for _ in range(U)]  # may include u
    grid, expected = per_neighbour_weights(ys, nbrs, kappa)
    model = ExactPinballRisk(ys, nbrs, kappa)
    assert np.array_equal(model.grid, grid)
    for (ui, w), (ei, ew) in zip(model.task_w, expected):
        assert np.array_equal(ui, ei) and np.array_equal(w, ew)
