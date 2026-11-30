"""RevRoute stage 1: the process profile is the MAD of the revision increments alone."""
import numpy as np
import pandas as pd
import pytest

from autodelphirf.revroute.pooling.clustering import SparseTaskGeometry
from autodelphirf.revroute.pooling.geometry import (_profile_statistics, _suffix_profile_statistics,
                                                    build_task_geometry)


def test_the_profile_is_the_mad_of_the_increments():
    delta = np.array([0.0, 0.1, 0.1, 0.4, -0.2, 0.0, 0.3])
    med = np.median(delta)
    assert _profile_statistics(delta).tolist() == [float(np.median(np.abs(delta - med)))]


def test_a_mostly_zero_suffix_has_mad_zero():
    assert _profile_statistics(np.array([0., 0., 0., 0.5, -1.]))[0] == 0.


@pytest.mark.parametrize("n", [2, 3, 6, 11])
def test_batched_suffixes_equal_the_one_suffix_profile_exactly(n):
    rng = np.random.default_rng(n)
    delta = np.round(rng.normal(size=n), 2)
    delta[rng.random(n) < .3] = 0.
    starts = list(range(n - 1))
    batched = _suffix_profile_statistics(delta, starts)
    assert batched.shape == (len(starts), 1)
    for row, k in enumerate(starts):
        assert batched[row].tolist() == _profile_statistics(delta[k:]).tolist()


def test_the_distance_combines_the_mad_curve_and_stage():
    tasks = [("a", 0), ("a", 7), ("b", 0)]
    curves = [np.array([0., 1., 2.]), np.array([0., 1., 4.]), np.array([3., 1., 2.])]
    profiles = np.array([[0.2], [1.0], [-0.5]])
    g = SparseTaskGeometry(tasks, profiles, curves, np.array([0.5, 2.0, 1.0]))
    g.scales = {"proc": 0.25, "curve": 2., "stage": 0.5}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = curves[i], curves[j]
        n = min(len(a), len(b))
        proc = abs(profiles[i, 0] - profiles[j, 0])
        curve = np.linalg.norm(a[:n] - b[:n]) / np.sqrt(n)
        stage = abs(g.stages[i] - g.stages[j])
        assert g.raw_components(i, j).tolist() == pytest.approx([proc, curve, stage])
        assert g.distance(i, j) == pytest.approx(
            np.sqrt((proc / .25) ** 2 + (curve / 2.) ** 2 + (stage / .5) ** 2))


def test_build_task_geometry_has_one_process_column():
    rows = []
    for k, geo in enumerate(("aa", "bb", "cc")):
        for day, reference in enumerate(pd.date_range("2022-01-01", periods=30)):
            for lag in range(11):
                value = np.log1p((50 + day) * (1 + (0.1 + 0.05 * k) * min(lag, 6)))
                rows.append({"geo_value": geo, "reference_date": reference,
                             "report_date": reference + pd.Timedelta(days=lag), "lag": lag,
                             "log_value_7dav": value, "genuine_event": True})
    training = pd.DataFrame(rows)
    final = training[training.lag == 10].set_index(["geo_value", "reference_date"]).log_value_7dav
    training["log_value_target_7dav"] = final.reindex(
        pd.MultiIndex.from_frame(training[["geo_value", "reference_date"]])).to_numpy()
    geometry = build_task_geometry(training, 10, distance_backend="prototypes")
    assert len(geometry.tasks) == 3 * 10
    assert geometry.profiles.shape == (30, 1)
    assert np.isfinite(geometry.stages).all()
