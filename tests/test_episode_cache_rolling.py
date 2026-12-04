"""The rolling episode cache reuses a summary only for byte-identical inputs."""
import numpy as np

from autodelphirf.revroute.pooling import geometry as geo


def request(key, lags, values, target, L=10):
    return (key, np.asarray(lags, float), np.asarray(values, float), float(target), L)


def same(a, b):
    if a is None or b is None:
        return a is b
    return (a.profiles.keys() == b.profiles.keys()
            and all(a.profiles[k].tobytes() == b.profiles[k].tobytes() for k in a.profiles)
            and all(a.trajectories[k].tobytes() == b.trajectories[k].tobytes() for k in a.trajectories))


def test_rolling_cache_reuses_only_identical_episodes():
    rng = np.random.default_rng(0)
    first = [request(("g", i, 10, "v"), [0, 2, 5, 7], rng.normal(size=4), rng.normal()) for i in range(6)]
    cache = geo.EpisodeSummaryCache(rolling=True)
    cache.populate(first)
    assert (cache.hits, cache.misses) == (0, 6)
    # next origin: two episodes leave the window, one changes its values, one changes only its target,
    # one keeps its key with a NaN, two are new
    second = first[2:4] + [request(first[4][0], [0, 2, 5, 7], first[4][2] + 1e-15, first[4][3]),
                           request(first[5][0], [0, 2, 5, 7], first[5][2], first[5][3] + 1.0),
                           request(("g", 9, 10, "v"), [0, 3, np.nan], [1.0, 2.0, 3.0], 4.0),
                           request(("g", 10, 10, "v"), [0, 1], [1.0, 2.0], np.nan)]
    cache.populate(second)
    assert (cache.hits, cache.misses) == (2, 10)
    assert set(cache._summaries) == {r[0] for r in second}  # only the latest origin's episodes kept
    for r in second:
        assert same(cache.get(r[0]), geo._summarize_episode(r)[1])
    cache.populate(second)  # identical inputs again, NaN included: all reused
    assert cache.hits == 8
