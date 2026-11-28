"""BV-Pinball-Q: quantile-specific bias--variance pooling after RevRoute's similarity stage."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import betainc

from autodelphirf.revroute.pooling.bv_pinball import (
    QUANTILE_LEVELS, ExactPinballRisk, quantile_adaptive_partitions, cdf_credibility,
    exact_delta_batch, exact_own_risk, greedy_merge, pooled_kappa)
from autodelphirf.revroute.pooling.clustering import SparseTaskGeometry


def _tasks(seed=0, n_tasks=12):
    """Two groups of tasks with different revision distributions; neighbours within a group."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 40, n_tasks)
    ys = [np.round(rng.normal(0.0 if u < n_tasks // 2 else 0.6, 0.3, s), 2) for u, s in enumerate(sizes)]
    half = n_tasks // 2
    nbrs = [np.array([v for v in (range(half) if u < half else range(half, n_tasks)) if v != u])
            for u in range(n_tasks)]
    return ys, nbrs


def _pinball_risk(atoms, weights, q, tau):
    e = atoms - q
    return float((weights * e * (tau - (e < 0))).sum())


def _direct_delta(model, sa, sb, tau):
    """Delta from its definition, atom by atom: law of the ceil(n tau)-th order statistic."""
    def law(st, n):
        w = st[1] / st[1].sum(); F = np.cumsum(w)
        k = max(int(np.ceil(n * tau - 1e-9)), 1)
        G = betainc(k, n - k + 1, np.clip(F, 0, 1))
        return np.diff(np.r_[0.0, G])

    def risk(st_ref, st_est):
        w = st_ref[1] / st_ref[1].sum()
        p = law(st_est, st_est[0])
        return sum(p[j] * _pinball_risk(model.grid, w, model.grid[j], tau)
                   for j in np.flatnonzero(p > 0))

    sc = model.merge_state(sa, sb); n = sa[0] + sb[0]
    return (sa[0] / n) * (risk(sa, sc) - risk(sa, sa)) + (sb[0] / n) * (risk(sb, sc) - risk(sb, sb))


def test_pooled_kappa_truncates_once_after_summing():
    # Per origin the second heterogeneity is negative; summed first, it is positive.
    assert pooled_kappa([(1.0, 0.5), (1.0, -0.25)]) == pytest.approx(2.0 / 0.25)
    assert pooled_kappa([(1.0, -0.1)]) == np.inf  # no heterogeneity: full borrowing


def test_cdf_credibility_matches_the_energy_identity_and_ignores_block_size():
    ys, nbrs = _tasks()
    kappa, info = cdf_credibility(ys, nbrs)
    grid_size = info["grid"]
    for block in (1, 2, 7, grid_size - 1, grid_size, 10_000):  # grid_size - 1 leaves one column
        assert cdf_credibility(ys, nbrs, block=block)[1] == info
    # Within-task part: int F(1 - F) dy = E|X - X'| / 2 for one task's empirical CDF.
    y = ys[0]; grid = np.unique(y); F = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    assert (F[:-1] * (1 - F[:-1]) * np.diff(grid)).sum() == pytest.approx(
        np.abs(y[:, None] - y[None, :]).mean() / 2, abs=1e-12)
    assert np.isfinite(kappa) and kappa > 0


def test_exact_delta_batch_equals_one_at_a_time_and_the_definition():
    ys, nbrs = _tasks(seed=3)
    model = ExactPinballRisk(ys, nbrs, kappa=4.0)
    states = [model.init_state(np.array([u])) for u in range(len(ys))]
    for tau in (0.01, 0.5, 0.9):
        batch = exact_delta_batch(model, states[0], states[1:], tau)
        single = [exact_delta_batch(model, states[0], [s], tau)[0] for s in states[1:]]
        assert batch.tolist() == single  # bitwise
        for c in (1, 5, 9):
            assert batch[c - 1] == pytest.approx(_direct_delta(model, states[0], states[c], tau),
                                                 abs=1e-12)
        assert exact_own_risk(model, states[0], tau) >= 0


def test_greedy_merge_stops_at_a_local_optimum():
    ys, nbrs = _tasks(seed=5)
    model = ExactPinballRisk(ys, nbrs, kappa=4.0)
    n = np.array([len(y) for y in ys])
    for tau in (0.1, 0.5):
        labels, stats = greedy_merge(np.arange(len(ys)), nbrs, lambda m: int(n[m].sum()),
                                     lambda sa, scs: exact_delta_batch(model, sa, scs, tau),
                                     model.merge_state, model.init_state)
        assert stats["merges"] == len(ys) - (labels.max() + 1)
        pools = {p: np.flatnonzero(labels == p) for p in np.unique(labels)}
        state = {p: model.init_state(m) for p, m in pools.items()}
        for a, members in pools.items():
            neighbours = {labels[v] for u in members for v in nbrs[u]} - {a}
            for b in neighbours:  # no admissible merge is left
                assert exact_delta_batch(model, state[a], [state[b]], tau)[0] >= 0
        # Pools never span the two unrelated neighbourhoods.
        assert all(len({u < len(ys) // 2 for u in m}) == 1 for m in pools.values())


def test_partitions_do_not_depend_on_the_number_of_workers():
    ys, nbrs = _tasks(seed=7)
    one = quantile_adaptive_partitions(np.arange(len(ys)), ys, nbrs, 3.0, workers=1)
    many = quantile_adaptive_partitions(np.arange(len(ys)), ys, nbrs, 3.0, workers=3)
    assert set(one) == set(QUANTILE_LEVELS)
    assert all(np.array_equal(one[t][0], many[t][0]) for t in one)


def _plan_fixture(monkeypatch, n_origins=3):
    import autodelphirf.revroute.pooling.plan as plan
    ys, nbrs = _tasks(seed=11, n_tasks=8)
    tasks = [("a", 0), ("a", 7), ("a", 14), ("a", 21), ("b", 0), ("b", 7), ("b", 14), ("b", 21)]
    g = SparseTaskGeometry(tasks, np.arange(8.0).reshape(8, 1), [np.zeros(3)] * 8, np.zeros(8))
    prototypes = SimpleNamespace(rows=[np.arange(len(y)) for y in ys])
    monkeypatch.setattr(plan, "rolling_completed_training", lambda prepared, cutoff, days: prepared)
    monkeypatch.setattr(plan, "sparse_task_pooling",
                        lambda *a, **k: (g, np.arange(8), .1, None, prototypes))
    # Origins differ: each cutoff shifts the revisions a little.
    counter = {"k": 0}

    def targets(training, target_lag, prototypes, **kwargs):
        counter["k"] += 1
        return [y + 0.01 * counter["k"] for y in ys]

    monkeypatch.setattr(plan, "revision_targets", targets)
    schedule = pd.DataFrame({"test_date": pd.date_range("2022-03-01", periods=n_origins, freq="7D"),
                             "training_days": [10] * n_origins, "target_lag": [28] * n_origins,
                             "target_column": ["log_value_target_7dav"] * n_origins})
    return plan, schedule


def test_learned_pools_by_quantile(tmp_path, monkeypatch):
    plan, schedule = _plan_fixture(monkeypatch)
    path = plan.learn_task_pools(pd.DataFrame(), schedule, tmp_path / "revroute_pools.csv",
                                 min_pool_rows=200, pool_rule="quantile_adaptive")
    assert path.name == "revroute_pools_by_quantile.csv"
    by_tau = pd.read_csv(path)
    assert sorted(by_tau.tau.unique()) == list(QUANTILE_LEVELS)
    assert len(by_tau) == 3 * 8 * len(QUANTILE_LEVELS)
    # revroute_pools.csv: one row per task, the median partition.
    single = pd.read_csv(tmp_path / "revroute_pools.csv")
    median = by_tau[np.isclose(by_tau.tau, 0.5)].drop(columns="tau")
    pd.testing.assert_frame_equal(single.reset_index(drop=True), median.reset_index(drop=True))
    summary = pd.read_csv(tmp_path / "revroute_pool_summary.csv")
    assert summary.pool_rule.tolist() == ["quantile_adaptive"] * 3
    assert summary.min_pool_rows.tolist() == [0, 0, 0]  # not used by this rule
    # 10-day window: each 7-day-apart origin pools itself and the previous one.
    assert summary.kappa_origins_pooled.tolist() == [1, 2, 2]
    expected = [pooled_kappa(list(zip(summary.kappa_W, summary.kappa_H_raw))[max(0, i - 1):i + 1])
                for i in range(3)]
    assert summary.kappa.tolist() == pytest.approx(expected, rel=1e-14)  # CSV round trip


def test_an_update_pools_kappa_with_the_stored_history(tmp_path, monkeypatch):
    plan, schedule = _plan_fixture(monkeypatch)
    full = tmp_path / "full"; full.mkdir()
    plan.learn_task_pools(pd.DataFrame(), schedule, full / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive")
    plan, _ = _plan_fixture(monkeypatch)  # restart the per-origin revisions
    step = tmp_path / "step"; step.mkdir()
    plan.learn_task_pools(pd.DataFrame(), schedule.head(2), step / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive")
    plan.learn_task_pools(pd.DataFrame(), schedule, step / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive", preserve_existing=True)
    for name in ("revroute_pools_by_quantile.csv", "revroute_pool_summary.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(full / name), pd.read_csv(step / name))


def test_unknown_pool_rule_is_rejected(tmp_path):
    import autodelphirf.revroute.pooling.plan as plan
    with pytest.raises(ValueError, match="pool_rule"):
        plan.learn_task_pools(pd.DataFrame(), pd.DataFrame(), tmp_path / "p.csv", min_pool_rows=0,
                              pool_rule="largest")


def test_dataset_config_reads_the_pool_rule(tmp_path):
    from autodelphirf.core.config import load_dataset_config, write_resolved_config
    base = {"name": "x", "prepared_dir": "p", "output_dir": "o", "model_methods": ["delphirf"]}
    path = tmp_path / "d.json"
    path.write_text(json.dumps(base))
    config = load_dataset_config(path)
    assert (config.revroute_pool_rule, config.revroute_pool_workers, config.revroute_fit_cores) == \
        ("min_rows", 1, 1)
    path.write_text(json.dumps({**base, "revroute_pool_rule": "quantile_adaptive",
                                "revroute_pool_workers": 9, "revroute_fit_cores": 4}))
    config = load_dataset_config(path)
    assert (config.revroute_pool_rule, config.revroute_pool_workers, config.revroute_fit_cores) == \
        ("quantile_adaptive", 9, 4)
    resolved = json.loads(write_resolved_config(config, tmp_path / "r.json").read_text())
    assert resolved["revroute_pool_rule"] == "quantile_adaptive"
    for bad in ({"revroute_pool_rule": "largest"}, {"revroute_fit_cores": 0},
                {"revroute_pool_workers": True}):
        path.write_text(json.dumps({**base, **bad}))
        with pytest.raises(ValueError):
            load_dataset_config(path)
