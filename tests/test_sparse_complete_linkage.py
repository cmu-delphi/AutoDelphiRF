"""coherence_preserving_pools: the sparse heap and the dense matrix give the same pools; auto picks by size."""
from types import SimpleNamespace

import numpy as np
import pytest

from autodelphirf.revroute.pooling import clustering
from autodelphirf.revroute.pooling.clustering import coherence_preserving_pools


def dense_reference(geometry, threshold):
    """The previous implementation: greedy complete linkage on the full n x n matrix."""
    n = len(geometry.tasks)
    if n <= 1:
        return np.zeros(max(n, 0), int)
    cache = geometry._cache
    if not cache:
        return np.arange(n)
    pairs = np.array(list(cache), dtype=np.int64).reshape(-1, 2)
    values = np.array(list(cache.values()), dtype=float)
    admissible = np.isfinite(values) & (values <= threshold)
    matrix = np.full((n, n), np.inf)
    rows, columns = pairs[admissible, 0], pairs[admissible, 1]
    matrix[rows, columns] = values[admissible]
    matrix[columns, rows] = values[admissible]
    np.fill_diagonal(matrix, np.inf)
    members = {i: [i] for i in range(n)}
    while True:
        a, b = np.unravel_index(int(np.argmin(matrix)), matrix.shape)
        a, b = int(a), int(b)
        best = matrix[a, b]
        if not np.isfinite(best) or best > threshold:
            break
        if a > b:
            a, b = b, a
        np.maximum(matrix[a], matrix[b], out=matrix[a])
        matrix[:, a] = matrix[a]
        matrix[b, :] = np.inf
        matrix[:, b] = np.inf
        matrix[a, a] = np.inf
        members[a] = members[a] + members.pop(b)
    labels = np.zeros(n, int)
    for new_label, key in enumerate(sorted(members, key=lambda k: sorted(
            geometry.tasks[i] for i in members[k]))):
        for member in members[key]:
            labels[member] = new_label
    return labels


def random_geometry(seed, n, density, levels):
    """Tasks sorted by identifier; queried pairs with heavily tied values, some +inf."""
    rng = np.random.default_rng(seed)
    tasks = sorted((f"g{rng.integers(0, max(2, n // 5)):03d}", int(lag)) for lag in rng.permutation(n))
    tasks = sorted(set(tasks))
    n = len(tasks)
    cache = {}
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                value = float(rng.integers(0, levels)) / levels  # few distinct values: many ties
                if rng.random() < 0.05:
                    value = np.inf
                cache[(i, j)] = value
    return SimpleNamespace(tasks=tasks, _cache=cache)


@pytest.mark.parametrize("seed", range(40))
def test_sparse_and_dense_complete_linkage_give_the_same_pools(seed):
    rng = np.random.default_rng(1000 + seed)
    geometry = random_geometry(seed, n=int(rng.integers(2, 80)), density=float(rng.uniform(0.05, 0.9)),
                               levels=int(rng.integers(1, 6)))
    threshold = float(rng.uniform(0.0, 1.0))
    expected = dense_reference(geometry, threshold)
    for method in ("sparse", "dense", "auto"):
        assert np.array_equal(coherence_preserving_pools(geometry, threshold, method=method), expected)


def test_auto_uses_dense_up_to_the_task_limit(monkeypatch):
    used = []
    monkeypatch.setattr(clustering, "_dense_complete_linkage", lambda g, t, *rest: used.append("dense") or np.arange(len(g.tasks)))
    monkeypatch.setattr(clustering, "_sparse_complete_linkage", lambda g, t, *rest: used.append("sparse") or np.arange(len(g.tasks)))
    monkeypatch.setattr(clustering, "DENSE_LINKAGE_MAX_TASKS", 3)
    for n in (3, 4):  # two different admissible distances: not the equal-value path
        coherence_preserving_pools(SimpleNamespace(tasks=[("a", i) for i in range(n)],
                                                   _cache={(0, 1): 0.0, (1, 2): 0.5}), 1.0)
    assert used == ["dense", "sparse"]
    # One admissible distance: the equal-value path, neither engine.
    coherence_preserving_pools(SimpleNamespace(tasks=[("a", i) for i in range(4)], _cache={(0, 1): 0.0}), 1.0)
    assert used == ["dense", "sparse"]
    with pytest.raises(ValueError, match="method must be"):
        coherence_preserving_pools(SimpleNamespace(tasks=[("a", 1), ("a", 2)], _cache={}), 1.0, method="x")


def test_merges_follow_the_lowest_index_pair_among_ties():
    # All pairs at distance 0, except 0-2 unqueried: complete linkage can join 0 with 1 or
    # 1 with 2 but never all three; the lowest pair (0, 1) goes first.
    geometry = SimpleNamespace(tasks=[("a", 1), ("a", 2), ("a", 3)], _cache={(0, 1): 0.0, (1, 2): 0.0})
    for method in ("sparse", "dense"):
        assert coherence_preserving_pools(geometry, 1.0, method=method).tolist() == [0, 0, 1]
    assert dense_reference(geometry, 1.0).tolist() == [0, 0, 1]


@pytest.mark.parametrize("method", ["sparse", "dense"])
def test_degenerate_inputs(method):
    pools = lambda g: coherence_preserving_pools(g, 1.0, method=method).tolist()  # noqa: E731
    assert pools(SimpleNamespace(tasks=[("a", 1)], _cache={})) == [0]
    assert pools(SimpleNamespace(tasks=[("a", 1), ("b", 1)], _cache={})) == [0, 1]
    assert pools(SimpleNamespace(tasks=[("a", 1), ("b", 1)], _cache={(0, 1): 2.0})) == [0, 1]


@pytest.mark.parametrize("seed", range(60))
def test_equal_value_fast_path_gives_the_heap_pools(seed):
    # All admissible pairs at one distance (HSA geometries: every one exactly 0), plus pairs above
    # the threshold and +inf, with a random admissible graph: the auto path takes the fast route.
    rng = np.random.default_rng(5000 + seed)
    n = int(rng.integers(2, 120))
    tasks = [(f"g{i // 7:03d}", i % 7) for i in range(n)]
    cache = {}
    density = float(rng.uniform(0.05, 0.95))
    level = float(rng.choice([0.0, 0.3]))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                cache[(i, j)] = level if rng.random() < 0.8 else float(rng.choice([2.0, np.inf]))
    geometry = SimpleNamespace(tasks=tasks, _cache=cache)
    expected = coherence_preserving_pools(geometry, 1.0, method="sparse")
    assert np.array_equal(coherence_preserving_pools(geometry, 1.0), expected)
    assert np.array_equal(dense_reference(geometry, 1.0), expected)


@pytest.mark.parametrize("seed", range(40))
def test_bitset_equal_value_linkage_gives_the_array_pools(seed, monkeypatch):
    """The compiled bit-matrix path (with numba) and the array path give the same pools, across word
    boundaries (n around multiples of 64)."""
    # The equal-value engine and its bitset limit are shared by both backends.
    from autodelphirf.revroute.pooling.shared import _merge_kernels, clustering
    if not _merge_kernels.AVAILABLE:
        pytest.skip("numba is optional and not installed")
    rng = np.random.default_rng(9000 + seed)
    n = int(rng.choice([2, 63, 64, 65, 127, 128, 129, int(rng.integers(2, 400))]))
    tasks = [(f"g{i // 9:03d}", i % 9) for i in range(n)]
    density = float(rng.uniform(0.02, 0.98))
    m = rng.random((n, n)) < density
    i, j = np.nonzero(np.triu(m, 1))
    pairs = np.stack([i, j], axis=1).astype(np.int64)
    if not len(pairs):  # the equal-value path is only taken with admissible pairs
        pairs = np.array([[0, n - 1]], np.int64)
    geometry = SimpleNamespace(tasks=tasks)
    fast = clustering._equal_value_complete_linkage(geometry, pairs)
    monkeypatch.setattr(clustering, "BITSET_LINKAGE_MAX_BYTES", 0)
    slow = clustering._equal_value_complete_linkage(geometry, pairs)
    assert np.array_equal(fast, slow)
