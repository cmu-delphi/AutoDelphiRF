"""BV-Pinball-Q: quantile-specific bias--variance pooling after RevRoute's similarity stage."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import betainc

from autodelphirf.revroute.pooling.bv_pinball import (
    QUANTILE_LEVELS, ExactPinballRisk, quantile_adaptive_partitions, cdf_credibility,
    exact_delta_batch, exact_own_risk, greedy_merge, pooled_kappa, round_targets)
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
    def dense(st):  # full-grid weights of a pool state, in either representation
        if model.dense:
            return st[1]
        w = np.zeros(model.G); w[st[1]] = st[2]
        return w

    def law(st, n):
        w = dense(st) / dense(st).sum(); F = np.cumsum(w)
        k = max(int(np.ceil(n * tau - 1e-9)), 1)
        G = betainc(k, n - k + 1, np.clip(F, 0, 1))
        return np.diff(np.r_[0.0, G])

    def risk(st_ref, st_est):
        w = dense(st_ref) / dense(st_ref).sum()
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


@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_exact_delta_batch_equals_one_at_a_time_and_the_definition(representation):
    ys, nbrs = _tasks(seed=3)
    model = ExactPinballRisk(ys, nbrs, kappa=4.0, representation=representation)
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
    # One task-level pool file: the median partition is its tau = 0.5 rows (no separate copy).
    assert not (tmp_path / "revroute_pools.csv").exists()
    from autodelphirf.core.io import read_pool_assignments
    single = read_pool_assignments(tmp_path, parse_dates=False)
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
    # Byte for byte: the stored kappa history and thresholds must be read back exactly (pandas'
    # default float parser can change the last bit, and with it kappa and near-tie merges).
    for name in ("revroute_pools_by_quantile.csv", "revroute_pool_summary.csv"):
        assert (full / name).read_bytes() == (step / name).read_bytes(), name


def test_stored_pool_files_are_read_back_exactly(tmp_path, monkeypatch):
    plan, schedule = _plan_fixture(monkeypatch, n_origins=2)
    seen = {}
    real = plan.pooled_kappa
    monkeypatch.setattr(plan, "pooled_kappa", lambda history: seen.setdefault(len(seen), list(history)) and real(history))
    plan.learn_task_pools(pd.DataFrame(), schedule.head(1), tmp_path / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive")
    summary = tmp_path / "revroute_pool_summary.csv"
    frame = pd.read_csv(summary)
    frame.loc[0, "kappa_W"], frame.loc[0, "kappa_H_raw"] = 0.20150964312781308, 1.0000000000000002
    frame.to_csv(summary, index=False)
    plan.learn_task_pools(pd.DataFrame(), schedule, tmp_path / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive", preserve_existing=True)
    assert seen[1][0] == (0.20150964312781308, 1.0000000000000002)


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


def test_every_entry_point_defaults_to_quantile_adaptive():
    import inspect
    from autodelphirf.core.config import DatasetConfig
    from autodelphirf.core.defaults import DEFAULT_REVROUTE_POOL_RULE
    from autodelphirf.models.revroute_delphirf import prepare_revroute_delphirf
    from autodelphirf.pre_diagnosis.preparation import PreparationSpec, build_spec
    from autodelphirf.revroute.pooling.plan import learn_task_pools
    assert DEFAULT_REVROUTE_POOL_RULE == "quantile_adaptive"
    for function in (learn_task_pools, prepare_revroute_delphirf, build_spec):
        assert inspect.signature(function).parameters[
            "pool_rule" if function is not build_spec else "revroute_pool_rule"
        ].default == DEFAULT_REVROUTE_POOL_RULE, function.__name__
    for cls in (DatasetConfig, PreparationSpec):
        field = {f.name: f for f in __import__("dataclasses").fields(cls)}["revroute_pool_rule"]
        assert field.default == DEFAULT_REVROUTE_POOL_RULE, cls.__name__


def test_a_dataset_file_without_a_pool_rule_keeps_min_rows(tmp_path):
    from autodelphirf.core.config import load_dataset_config
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"name": "x", "prepared_dir": "p", "output_dir": "o",
                                "model_methods": ["delphirf"]}))
    assert load_dataset_config(path).revroute_pool_rule == "min_rows"


# ------------------------------------------------- degenerate origins and the pooled kappa over time
def test_an_origin_without_within_task_degrees_of_freedom_estimates_nothing():
    ys = [np.array([0.1 * u]) for u in range(6)]  # every task has one row
    nbrs = [np.array([v for v in range(6) if v != u]) for u in range(6)]
    kappa, info = cdf_credibility(ys, nbrs)
    assert np.isnan(info["W"]) and np.isnan(info["H_raw"]) and info["within_df"] == 0
    assert info["estimable"] is False and kappa == np.inf


def test_an_origin_without_neighbour_rows_estimates_only_the_within_part():
    ys, _ = _tasks(seed=2)
    kappa, info = cdf_credibility(ys, [np.array([], int) for _ in ys])
    assert np.isfinite(info["W"]) and info["W"] > 0
    assert np.isnan(info["H_raw"]) and info["estimable"] is False and kappa == np.inf


def test_pooled_kappa_skips_components_an_origin_could_not_estimate():
    nan = float("nan")
    # A degenerate origin carries no information; it no longer makes the window infinite.
    assert pooled_kappa([(nan, nan), (1.0, 0.25), (2.0, 0.5)]) == pytest.approx(3.0 / 0.75)
    # Components from different origins: ratio of the two means.
    assert pooled_kappa([(1.0, nan), (2.0, 0.5)]) == pytest.approx(1.5 / 0.5)
    assert pooled_kappa([(nan, nan)]) == np.inf
    assert pooled_kappa([(1.0, nan)]) == np.inf
    # Without missing values the computation is the earlier sum ratio, bit for bit.
    rng = np.random.default_rng(0)
    for _ in range(50):
        history = [(float(w), float(h)) for w, h in rng.uniform(-0.2, 1, (int(rng.integers(1, 9)), 2))]
        Wsum, Hsum = sum(w for w, _ in history), max(0.0, sum(h for _, h in history))
        assert pooled_kappa(history) == (Wsum / Hsum if Hsum > 0 else np.inf)


def _degenerate_first_origin(monkeypatch):
    plan, schedule = _plan_fixture(monkeypatch, n_origins=4)
    ys, _ = _tasks(seed=11, n_tasks=8)
    counter = {"k": 0}

    def targets(training, target_lag, prototypes, **kwargs):
        counter["k"] += 1
        if counter["k"] == 1:  # first origin: one row per task, no within-task degrees of freedom
            return [y[:1] for y in ys]
        return [y + 0.01 * counter["k"] for y in ys]

    monkeypatch.setattr(plan, "revision_targets", targets)
    return plan, schedule


def test_a_degenerate_origin_does_not_poison_later_windows(tmp_path, monkeypatch):
    plan, schedule = _degenerate_first_origin(monkeypatch)
    plan.learn_task_pools(pd.DataFrame(), schedule, tmp_path / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive")
    s = pd.read_csv(tmp_path / "revroute_pool_summary.csv")
    assert np.isnan(s.kappa_W[0]) and np.isnan(s.kappa_H_raw[0])
    assert s.kappa_full_borrowing.tolist() == [True, False, False, False]
    assert s.kappa_estimable_at_origin.tolist() == [False, True, True, True]
    # Origin 2's 10-day window holds origins 1 and 2; only origin 2 informs kappa.
    assert s.kappa_origins_pooled.tolist() == [1, 2, 2, 2]
    assert s.kappa_origins_with_W.tolist() == [0, 1, 2, 2]
    assert s.kappa[1] == pytest.approx(s.kappa_W[1] / s.kappa_H_raw[1], rel=1e-14)
    assert np.isfinite(s.kappa[1:]).all()


def test_an_update_after_a_degenerate_origin_matches_a_full_run(tmp_path, monkeypatch):
    plan, schedule = _degenerate_first_origin(monkeypatch)
    full = tmp_path / "full"; full.mkdir()
    plan.learn_task_pools(pd.DataFrame(), schedule, full / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive")
    plan, _ = _degenerate_first_origin(monkeypatch)
    step = tmp_path / "step"; step.mkdir()
    for n in (1, 2, 4):  # the degenerate origin's NaNs round-trip through the stored summary
        plan.learn_task_pools(pd.DataFrame(), schedule.head(n), step / "revroute_pools.csv",
                              min_pool_rows=0, pool_rule="quantile_adaptive",
                              preserve_existing=n > 1)
    for name in ("revroute_pools_by_quantile.csv", "revroute_pool_summary.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(full / name), pd.read_csv(step / name))


# ------------------------------------------------------------- dense and sparse pool representations
@pytest.mark.parametrize("seed", range(12))
def test_sparse_and_dense_representations_are_bit_identical(seed):
    rng = np.random.default_rng(seed)
    U = 30
    sizes = rng.integers(0, 25, U)
    ys = [np.round(rng.normal(rng.normal(0, .5), rng.uniform(.05, .6), s), int(rng.integers(1, 4)))
          for s in sizes]
    nbrs = [np.array(sorted(set(rng.choice(U, int(rng.integers(0, 7)), replace=False)) - {u}), int)
            for u in range(U)]
    kappa = [0.0, 0.7, 4.0, np.inf][seed % 4]
    d = ExactPinballRisk(ys, nbrs, kappa, representation="dense")
    s_ = ExactPinballRisk(ys, nbrs, kappa, representation="sparse")
    groups = [np.sort(rng.choice(U, int(rng.integers(1, 5)), replace=False)) for _ in range(8)]
    sd = [d.init_state(g) for g in groups]; ss = [s_.init_state(g) for g in groups]
    sd.append(d.merge_state(sd[0], sd[1])); ss.append(s_.merge_state(ss[0], ss[1]))
    for a in range(len(sd)):
        full = np.zeros(d.G); full[ss[a][1]] = ss[a][2]
        assert np.array_equal(full, sd[a][1])
        for tau in QUANTILE_LEVELS:
            assert exact_delta_batch(d, sd[a], sd, tau).tolist() == \
                exact_delta_batch(s_, ss[a], ss, tau).tolist()
    n = np.array([len(y) for y in ys])
    for tau in (0.01, 0.5, 0.99):
        parts = [greedy_merge(np.arange(U), nbrs, lambda m: int(n[m].sum()),
                              lambda sa, scs, m=m: exact_delta_batch(m, sa, scs, tau),
                              m.merge_state, m.init_state)[0] for m in (d, s_)]
        assert np.array_equal(*parts)


def test_auto_representation_switches_on_grid_size():
    ys, nbrs = _tasks(seed=1)
    assert ExactPinballRisk(ys, nbrs, 1.0).dense
    assert not ExactPinballRisk(ys, nbrs, 1.0, dense_bytes=1).dense
    with pytest.raises(ValueError, match="representation"):
        ExactPinballRisk(ys, nbrs, 1.0, representation="compressed")


# ----------------------------------------------------------------- optional rounding of the targets
def test_resolution_zero_keeps_the_targets_unchanged():
    ys, _ = _tasks(seed=3)
    out, delta = round_targets(ys, 0.0)
    assert out is ys and delta == 0.0


def test_rounding_moves_each_target_by_at_most_half_a_step():
    rng = np.random.default_rng(5)
    ys = [rng.standard_t(3, size=n) for n in (50, 1, 0, 300)]
    out, delta = round_targets(ys, 0.001)
    allrows = np.concatenate(ys)
    p10, p90 = np.quantile(allrows, [0.1, 0.9])
    assert delta == pytest.approx(0.001 * (p90 - p10), rel=1e-15)
    assert [len(y) for y in out] == [len(y) for y in ys]
    for a, b in zip(ys, out):
        assert np.all(np.abs(a - b) <= delta / 2 * (1 + 1e-12))
    # Values on the same grid point are exactly equal, so the grid shrinks.
    assert len(np.unique(np.concatenate(out))) < len(np.unique(allrows))


def test_rounding_uses_the_range_when_the_central_spread_is_zero():
    ys = [np.zeros(20), np.array([0.0, 1.0, 3.0])]
    _, delta = round_targets(ys, 0.01)
    assert delta == pytest.approx(0.03)
    same = [np.zeros(5), np.zeros(3)]
    out, delta = round_targets(same, 0.01)
    assert delta == 0.0 and out is same


def test_rounding_bounds_the_change_in_every_pool_risk():
    ys, nbrs = _tasks(seed=9)
    ys = [y + np.random.default_rng(u).normal(0, 1e-3, len(y)) for u, y in enumerate(ys)]
    rounded, delta = round_targets(ys, 0.01)
    exact, coarse = ExactPinballRisk(ys, nbrs, 4.0), ExactPinballRisk(rounded, nbrs, 4.0)
    for tau in (0.1, 0.5, 0.9):
        for u in range(len(ys)):
            a = exact_own_risk(exact, exact.init_state([u]), tau)
            b = exact_own_risk(coarse, coarse.init_state([u]), tau)
            assert abs(a - b) <= delta / 2 + 1e-12


def test_learned_pools_record_the_resolution(tmp_path, monkeypatch):
    plan, schedule = _plan_fixture(monkeypatch)
    plan.learn_task_pools(pd.DataFrame(), schedule, tmp_path / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive", pool_resolution=0.05)
    summary = pd.read_csv(tmp_path / "revroute_pool_summary.csv")
    assert summary.pool_resolution.tolist() == [0.05] * 3
    assert (summary.pool_resolution_step > 0).all()
    assert (summary.pool_target_values < summary.pool_target_values_exact).all()


def test_an_update_refuses_a_different_resolution(tmp_path, monkeypatch):
    plan, schedule = _plan_fixture(monkeypatch)
    plan.learn_task_pools(pd.DataFrame(), schedule.head(2), tmp_path / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule="quantile_adaptive")
    with pytest.raises(ValueError, match="pool_resolution 0.001 differs"):
        plan.learn_task_pools(pd.DataFrame(), schedule, tmp_path / "revroute_pools.csv",
                              min_pool_rows=0, pool_rule="quantile_adaptive",
                              preserve_existing=True, pool_resolution=0.001)


def test_the_resolution_defaults_to_exact_everywhere(tmp_path):
    import dataclasses, inspect
    from autodelphirf.core.config import DatasetConfig, load_dataset_config, write_resolved_config
    from autodelphirf.models.revroute_delphirf import prepare_revroute_delphirf
    from autodelphirf.pre_diagnosis.preparation import PreparationSpec, build_spec
    from autodelphirf.revroute.pooling.plan import learn_task_pools
    assert inspect.signature(learn_task_pools).parameters["pool_resolution"].default == 0
    assert inspect.signature(prepare_revroute_delphirf).parameters["pool_resolution"].default == 0
    assert inspect.signature(build_spec).parameters["revroute_pool_resolution"].default == 0
    for cls in (DatasetConfig, PreparationSpec):
        assert {f.name: f for f in dataclasses.fields(cls)}["revroute_pool_resolution"].default == 0
    base = {"name": "x", "prepared_dir": "p", "output_dir": "o", "model_methods": ["delphirf"]}
    path = tmp_path / "d.json"
    path.write_text(json.dumps(base))
    assert load_dataset_config(path).revroute_pool_resolution == 0.0
    path.write_text(json.dumps({**base, "revroute_pool_resolution": 0.001}))
    config = load_dataset_config(path)
    assert config.revroute_pool_resolution == 0.001
    assert json.loads(write_resolved_config(config, tmp_path / "r.json").read_text())[
        "revroute_pool_resolution"] == 0.001
    for bad in (-0.1, 0.5, True, "0.001"):
        path.write_text(json.dumps({**base, "revroute_pool_resolution": bad}))
        with pytest.raises(ValueError, match="revroute_pool_resolution"):
            load_dataset_config(path)


# ------------------------------------------------------------------ progress during a long backtest
@pytest.mark.parametrize("rule", ["quantile_adaptive", "min_rows"])
def test_checkpoints_and_progress_do_not_change_the_pool_files(tmp_path, monkeypatch, capsys, rule):
    plan, schedule = _plan_fixture(monkeypatch, n_origins=4)
    once = tmp_path / "once"; once.mkdir()
    plan.learn_task_pools(pd.DataFrame(), schedule, once / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule=rule)
    capsys.readouterr()  # only the second run's progress lines below
    plan, _ = _plan_fixture(monkeypatch, n_origins=4)  # restart the per-origin revisions
    monkeypatch.setattr(plan, "CHECKPOINT_SECONDS", 0.0)
    monkeypatch.setattr(plan, "PROGRESS_SECONDS", 0.0)
    seen = []
    real = pd.DataFrame.to_csv

    def spy(frame, path, *args, **kwargs):  # what is on disk after each checkpoint
        seen.append((Path(path).name, len(frame)))
        return real(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", spy)
    every = tmp_path / "every"; every.mkdir()
    plan.learn_task_pools(pd.DataFrame(), schedule, every / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule=rule)
    names = ["revroute_pools.csv" if rule == "min_rows" else "revroute_pools_by_quantile.csv"] + ["revroute_pool_summary.csv"]
    for name in names:
        assert (once / name).read_bytes() == (every / name).read_bytes(), name
    # Checkpoints after origins 1-3, then the final files: the summary grows one origin at a time.
    assert [n for name, n in seen if name == "revroute_pool_summary.csv"] == [1, 2, 3, 4]
    # Pool rows are flushed and released one origin at a time, rather than retained for a full rewrite.
    if rule == "min_rows":
        assert [n for name, n in seen if name == "revroute_pools.csv"] == [8] * 4
    else:
        assert [n for name, n in seen if name == "revroute_pools_by_quantile.csv"] == [72] * 4
        assert not any(name == "revroute_pools.csv" for name, _ in seen)
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("RevRoute pools:")]
    assert [l.split(" (")[0] for l in lines] == [f"RevRoute pools: origin {k} of 4" for k in range(1, 5)]


@pytest.mark.parametrize("rule", ["quantile_adaptive", "min_rows"])
def test_appended_checkpoints_equal_a_full_write_of_the_same_origins(tmp_path, monkeypatch, rule):
    """Later checkpoints append the new origins' rows; the files equal a full write of those origins."""
    plan, schedule = _plan_fixture(monkeypatch, n_origins=4)
    three = tmp_path / "three"; three.mkdir()
    plan.learn_task_pools(pd.DataFrame(), schedule.iloc[:3], three / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule=rule)
    plan, _ = _plan_fixture(monkeypatch, n_origins=4)
    monkeypatch.setattr(plan, "CHECKPOINT_SECONDS", 0.0)
    every = tmp_path / "every"; every.mkdir()
    names = ["revroute_pools.csv" if rule == "min_rows" else "revroute_pools_by_quantile.csv"]
    snap = {}
    real = pd.DataFrame.to_csv

    def spy(frame, path, *args, **kwargs):  # capture the completed origin-3 checkpoint
        result = real(frame, path, *args, **kwargs)
        if Path(path).name == "revroute_pool_summary.csv" and len(frame) == 3 and not snap:
            snap.update({n: (every / n).read_bytes() for n in names})
        return result

    monkeypatch.setattr(pd.DataFrame, "to_csv", spy)
    plan.learn_task_pools(pd.DataFrame(), schedule, every / "revroute_pools.csv", min_pool_rows=0, pool_rule=rule)
    assert set(snap) == set(names)
    for n in names:
        assert snap[n] == (three / n).read_bytes(), n


@pytest.mark.parametrize("rule", ["quantile_adaptive", "min_rows"])
def test_one_origin_per_call_appends_the_same_files(tmp_path, monkeypatch, rule):
    """backtest_by_origin learns one origin per call keeping the earlier ones: appending the new origin
    gives the files of a run of all origins at once, and of the full rewrite."""
    names = ["revroute_pools.csv" if rule == "min_rows" else "revroute_pools_by_quantile.csv"] + ["revroute_pool_summary.csv"]
    plan, schedule = _plan_fixture(monkeypatch, n_origins=4)
    once = tmp_path / "once"; once.mkdir()
    plan.learn_task_pools(pd.DataFrame(), schedule, once / "revroute_pools.csv", min_pool_rows=0, pool_rule=rule)
    for append in (True, False):
        plan, _ = _plan_fixture(monkeypatch, n_origins=4)
        monkeypatch.setattr(plan, "APPEND_PRESERVED", append)
        each = tmp_path / f"each_{append}"; each.mkdir()
        for k in range(4):
            plan.learn_task_pools(pd.DataFrame(), schedule.iloc[:k + 1], each / "revroute_pools.csv",
                                  min_pool_rows=0, pool_rule=rule, preserve_existing=k > 0)
        for name in names:
            assert (once / name).read_bytes() == (each / name).read_bytes(), (append, name)


@pytest.mark.parametrize("rule", ["quantile_adaptive", "min_rows"])
def test_bounded_by_origin_update_reads_only_summary_and_returns_current_pools(tmp_path, monkeypatch, rule):
    plan, schedule = _plan_fixture(monkeypatch, n_origins=3)
    plan.learn_task_pools(pd.DataFrame(), schedule.head(2), tmp_path / "revroute_pools.csv",
                          min_pool_rows=0, pool_rule=rule)
    plan, _ = _plan_fixture(monkeypatch, n_origins=3)
    calls = []
    real = plan.read_csv

    def record(path, **options):
        calls.append(Path(path).name)
        return real(path, **options)

    monkeypatch.setattr(plan, "read_csv", record)
    current = tmp_path / "origin_003.pools.csv"
    returned = plan.learn_task_pools(
        pd.DataFrame(), schedule, tmp_path / "revroute_pools.csv", min_pool_rows=0,
        pool_rule=rule, preserve_existing=True, current_output=current)
    assert returned == current
    assert calls == ["revroute_pool_summary.csv"]
    frame = pd.read_csv(current)
    assert frame.fold.unique().tolist() == [3]
    assert len(frame) == 8 * (9 if rule == "quantile_adaptive" else 1)
