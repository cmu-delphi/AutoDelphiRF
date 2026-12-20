"""The ``compact_exact`` pooling backend reproduces the reference pooling bit for bit.

Every test compares a ``revroute.pooling.compact`` function with the REFERENCE module
(``revroute.pooling``), never with another optimized version: neighbourhoods, credibility, task
references, stage-1 calibration / search / linkage, stage-2 partitions, chunked task summaries, and
``learn_task_pools`` end to end (pool files byte for byte).
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autodelphirf.revroute.pooling.shared import _merge_kernels as shared_kernels
from autodelphirf.revroute.pooling import bv_pinball as ref_bv
from autodelphirf.revroute.pooling import clustering as ref_cl
from autodelphirf.revroute.pooling import geometry as ref_geo
from autodelphirf.revroute.pooling import plan as ref_plan
from autodelphirf.revroute.pooling.compact import _merge_kernels as kernels
from autodelphirf.revroute.pooling.compact import bv_pinball as bv
from autodelphirf.revroute.pooling.compact import clustering as cl
from autodelphirf.revroute.pooling.compact import geometry as geo
from autodelphirf.revroute.pooling.compact.chunks import PreparedChunks

from test_batched_stage1_search import CASES, random_geometry, template_geometry

numba_only = pytest.mark.skipif(not kernels.AVAILABLE, reason="numba is optional and not installed")


# ----------------------------------------------------------------------------------------- problems
def _tasks_problem(seed, n_geo=7, lags=(0, 1, 2, 4, 7, 8), drop=0.25, max_rows=9, levels=12):
    """Tasks (location, lag) with some missing, revision values on a coarse grid (ties), some empty."""
    rng = np.random.default_rng(seed)
    tasks = [(f"{g:05d}", lag) for g in range(n_geo) for lag in lags if rng.random() > drop]
    k = len(tasks)
    geometry = ref_cl.SparseTaskGeometry(tasks, np.zeros((k, 2)), [np.zeros(3)] * k, np.zeros(k))
    ys = [np.round(rng.integers(0, levels, int(rng.integers(0, max_rows))) / 4 - 1, 2) for _ in tasks]
    ys[int(rng.integers(0, k))] = np.zeros(0)
    return geometry, ys


def _explicit(geometry):
    return [np.asarray(ref_cl.structural_candidates(geometry, i), int) for i in range(len(geometry.tasks))]


def _implicit(geometry):
    return cl.LagNeighbours.from_geometry(cl.SparseTaskGeometry(
        geometry.tasks, geometry.profiles, geometry.trajectories, geometry.stages))


SEEDS = range(10)


# ------------------------------------------------------------------------------- neighbourhoods
@pytest.mark.parametrize("seed", SEEDS)
def test_implicit_neighbourhood_lists_the_reference_candidates(seed):
    geometry, _ = _tasks_problem(seed)
    implicit, explicit = _implicit(geometry), _explicit(geometry)
    assert len(implicit) == len(explicit)
    for i, want in enumerate(explicit):
        assert np.array_equal(implicit[i], want)


@pytest.mark.parametrize("seed", SEEDS)
def test_credibility_equals_the_reference(seed):
    geometry, ys = _tasks_problem(seed)
    reference = ref_bv.cdf_credibility(ys, _explicit(geometry), groups=geometry.lags)
    for block in (None, 2, 5):
        assert bv.cdf_credibility(ys, _implicit(geometry), groups=geometry.lags, block=block) == reference


@numba_only
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kappa", [0.0, 0.7, 4.0, np.inf])
def test_task_references_equal_the_reference_bytes(seed, kappa):
    geometry, ys = _tasks_problem(seed, max_rows=40, levels=6)
    reference = ref_bv.ExactPinballRisk(ys, _explicit(geometry), kappa)
    compact = bv.ExactPinballRisk(ys, _implicit(geometry), kappa)
    assert compact._groups is not None
    for (ia, wa), (ib, wb) in zip(reference.task_w, compact.task_w):
        assert ia.dtype == ib.dtype and np.array_equal(ia, ib) and wa.tobytes() == wb.tobytes()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_greedy_merge_equals_the_reference(seed, representation):
    geometry, ys = _tasks_problem(seed, max_rows=15)
    n = np.array([len(y) for y in ys])
    labels = np.arange(len(ys)) // 2
    for tau in (0.1, 0.5, 0.9):
        out = []
        for mod, nbrs in ((ref_bv, _explicit(geometry)), (bv, _implicit(geometry))):
            model = mod.ExactPinballRisk(ys, nbrs, 2.0, representation=representation)
            out.append(mod.greedy_merge(labels, nbrs, lambda m: int(n[m].sum()),
                                        lambda sa, scs, m=model, mod=mod: mod.exact_delta_batch(m, sa, scs, tau),
                                        model.merge_state, model.init_state))
        (pa, sa), (pb, sb) = out
        assert np.array_equal(pa, pb) and sa["merges"] == sb["merges"]


@pytest.mark.parametrize("seed", SEEDS[:4])
@pytest.mark.parametrize("workers", [1, 3])
def test_quantile_partitions_equal_the_reference(seed, workers):
    geometry, ys = _tasks_problem(seed, max_rows=15)
    labels = np.arange(len(ys)) // 3
    want = ref_bv.quantile_adaptive_partitions(labels, ys, _explicit(geometry), 1.5, workers=1)
    got = bv.quantile_adaptive_partitions(labels, ys, _implicit(geometry), 1.5, workers=workers)
    assert want.keys() == got.keys()
    for tau in want:
        assert np.array_equal(want[tau][0], got[tau][0]) and want[tau][1]["merges"] == got[tau][1]["merges"]


# -------------------------------------------------------------------------------------- stage 1
MORE = CASES + [dict(seed=100 + s, n_geo=int(n), lags=lags, levels=lv, nan_share=ns)
                for s, (n, lags, lv, ns) in enumerate([
                    (30, list(range(0, 40, 3)), None, 0.0), (18, list(range(1, 25)), 2, 0.01),
                    (40, [1, 2, 3, 5, 8, 13, 21], 5, 0.0), (22, list(range(2, 30, 2)), None, 0.03)])]


def _compact_geometry(make):
    g = make()
    return cl.SparseTaskGeometry(g.tasks, g.profiles, g.trajectories, g.stages)


@pytest.mark.parametrize("case", MORE)
def test_calibration_equals_the_reference(case):
    make = random_geometry(**case)
    ref = ref_cl._calibrate_and_threshold(make())
    got = cl._calibrate_and_threshold(_compact_geometry(make))
    assert got[0] == ref[0] and got[3] == ref[3] and list(got[2]) == list(ref[2])
    assert np.array_equal(np.asarray(got[1], float), np.asarray(ref[1], float), equal_nan=True)
    ei, ej, ed = ref[4]
    keep = np.isfinite(ed) & (ed <= ref[3])            # the only E_0 edges the searches read
    assert np.array_equal(got[4][0], ei[keep]) and np.array_equal(got[4][1], ej[keep])
    assert got[4][2].tobytes() == ed[keep].tobytes()


@pytest.mark.parametrize("case", MORE)
@pytest.mark.parametrize("workers", [1, 3])
def test_search_equals_the_reference(case, workers):
    make = random_geometry(**case)
    ref = ref_cl.search_admissible_pairs(make(), workers=1)
    got = cl.search_admissible_pairs(_compact_geometry(make), workers=workers)
    assert got[0] == ref[0] and got[3] == ref[3]
    assert np.array_equal(got[1], ref[1], equal_nan=True) and list(got[2]) == list(ref[2])
    assert got[4].dtype == ref[4].dtype and np.array_equal(got[4], ref[4])
    assert got[5].tobytes() == ref[5].tobytes()


@pytest.mark.parametrize("seed", range(8))
def test_search_on_tied_geometries_equals_the_reference(seed):
    rng = np.random.default_rng(seed)
    make = template_geometry(seed, int(rng.integers(3, 40)),
                             sorted(rng.choice(np.arange(1, 25), 5, replace=False).tolist()),
                             templates=int(rng.integers(1, 4)))
    ref = ref_cl.search_admissible_pairs(make())
    got = cl.search_admissible_pairs(_compact_geometry(make))
    assert np.array_equal(got[4], ref[4]) and got[5].tobytes() == ref[5].tobytes()


def _linkage_problem(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 160))
    tasks = sorted((f"g{int(rng.integers(0, 30)):03d}", int(lag)) for lag in rng.permutation(400)[:n])
    m = int(rng.integers(0, n * (n - 1) // 2 + 1))
    a = rng.integers(0, n, m); b = rng.integers(0, n, m)
    key = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
    lo, hi = key // n, key % n
    lo, hi = lo[lo != hi], hi[lo != hi]
    flip = rng.random(len(lo)) < 0.5
    pairs = np.stack([np.where(flip, hi, lo), np.where(flip, lo, hi)], axis=1).astype(np.int64)
    levels = int(rng.integers(1, 6))
    values = rng.integers(0, levels + 1, len(lo)) / levels    # few distinct values: many ties
    values[rng.random(len(values)) < 0.03] = np.inf
    return SimpleNamespace(tasks=tasks), pairs, values, float(rng.uniform(0.2, 1.0))


@numba_only
@pytest.mark.parametrize("seed", range(300))
def test_compiled_linkage_equals_the_reference(seed):
    geometry, pairs, values, threshold = _linkage_problem(seed)
    want = ref_cl._sparse_complete_linkage(geometry, threshold, pairs, values)
    got = cl._sparse_complete_linkage(geometry, threshold, pairs, values)
    assert np.array_equal(got, want)


@numba_only
def test_duplicate_pairs_fall_back_to_the_dict_linkage():
    assert cl._compiled_complete_linkage_roots(3, np.array([[0, 1], [1, 0], [1, 2]], np.int64),
                                               np.array([0.1, 0.3, 0.2])) is None


# ------------------------------------------------------------------------- chunked task summaries
TARGET_LAG = 12


def _triangle(seed, n_geo=9, days=40):
    """A daily triangle: releases at lags 0..TARGET_LAG+1 converging to a final value; some releases not
    genuine; a few duplicated rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_geo):
        geo_value = f"{(g * 37) % 100:05d}"
        for d in pd.date_range("2021-01-01", periods=days):
            final = rng.normal(1.0, 0.3)
            for lag in range(TARGET_LAG + 2):
                value = final - rng.exponential(0.2) * np.exp(-lag / 4)
                rows.append({"geo_value": geo_value, "reference_date": d,
                             "report_date": d + pd.Timedelta(days=lag), "lag": lag,
                             "log_value_7dav": value, "log_value_target_7dav": final,
                             "target_date": d + pd.Timedelta(days=TARGET_LAG),
                             "genuine_event": bool(rng.random() > 0.2)})
    frame = pd.DataFrame(rows)
    return pd.concat([frame, frame.sample(frac=0.02, random_state=seed)], ignore_index=True)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("chunk", [1, 2, 4, 100])
def test_chunked_summaries_equal_the_reference_geometry(seed, chunk):
    frame = _triangle(seed)
    want = ref_geo.build_task_geometry(frame, TARGET_LAG)
    geos = sorted(frame.geo_value.unique())
    np.random.default_rng(seed).shuffle(geos)
    got = geo.assemble_task_geometry([
        geo.task_summaries(frame[frame.geo_value.isin(geos[i:i + chunk])], TARGET_LAG,
                           episode_cache=geo.EpisodeSummaryCache())
        for i in range(0, len(geos), chunk)])
    assert want.tasks == got.tasks
    assert want.profiles.tobytes() == got.profiles.tobytes()
    assert np.asarray(want.stages).tobytes() == np.asarray(got.stages).tobytes()
    for a, b in zip(want.trajectories, got.trajectories):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    for ra, rb in zip(want.rows, got.rows):
        assert want.case_revisions[ra].tobytes() == got.case_revisions[rb].tobytes()


def test_prepared_chunks_read_location_files_in_groups(tmp_path):
    frame = _triangle(0)
    for geo_value, rows in frame.groupby("geo_value"):
        rows.to_csv(tmp_path / f"{geo_value}.csv.gz", index=False)
    seen = []
    chunks = PreparedChunks(tmp_path, files_per_chunk=4, transform=lambda f: seen.append(len(f)) or f)
    got = pd.concat(list(chunks.chunks()), ignore_index=True)
    assert len(seen) == 3 and sum(seen) == len(frame)
    assert got.geo_value.map(type).eq(str).all()
    assert "log_value_7dav" in chunks.columns


# ------------------------------------------------------------------- learn_task_pools end to end
def _schedule(origins):
    return pd.DataFrame({"test_date": pd.to_datetime(origins), "target_lag": TARGET_LAG, "training_days": 25,
                         "testing_days": 7, "target_column": "log_value_target_7dav"})


@pytest.mark.parametrize("backend_input", ["frame", "chunks"])
def test_learn_task_pools_files_equal_the_reference(tmp_path, monkeypatch, backend_input):
    frame = _triangle(5, n_geo=8, days=60)
    schedule = _schedule(["2021-02-10", "2021-02-17", "2021-02-24"])
    files = ("revroute_pools_by_quantile.csv", "revroute_pool_summary.csv")   # the quantile rule's files
    prepared_dir = tmp_path / "prepared"; prepared_dir.mkdir()
    for geo_value, rows in frame.groupby("geo_value"):
        rows.to_csv(prepared_dir / f"{geo_value}.csv.gz", index=False)

    def transform(f):
        for c in ("reference_date", "report_date", "target_date"):
            f[c] = pd.to_datetime(f[c])
        return f

    whole = transform(pd.concat([pd.read_csv(p, dtype={"geo_value": str})
                                 for p in sorted(prepared_dir.glob("*.csv.gz"))], ignore_index=True))
    results = {}
    for backend in ("reference", "compact_exact"):
        monkeypatch.setenv("AUTODELPHIRF_POOL_BACKEND", backend)
        out = tmp_path / backend; out.mkdir()
        prepared = whole
        if backend == "compact_exact" and backend_input == "chunks":
            prepared = PreparedChunks(prepared_dir, files_per_chunk=3, transform=transform)
        # one origin at a time (backtest_by_origin): fresh first, then preserving the earlier origins
        for k in range(len(schedule)):
            ref_plan.learn_task_pools(prepared, schedule.iloc[:k + 1], out / "revroute_pools.csv",
                                      preserve_existing=k > 0,
                                      pool_workers=2, pool_resolution=0.001)
        results[backend] = {f: (out / f).read_bytes() for f in files}
        assert not (out / "revroute_pools.csv").exists()
    for f in files:
        assert results["compact_exact"][f] == results["reference"][f], f


def test_the_reference_backend_is_the_default(monkeypatch):
    monkeypatch.delenv("AUTODELPHIRF_POOL_BACKEND", raising=False)
    calls = []
    import autodelphirf.revroute.pooling.compact.plan as compact_plan
    monkeypatch.setattr(compact_plan, "learn_task_pools", lambda *a, **k: calls.append(1))
    with pytest.raises(Exception):
        ref_plan.learn_task_pools(pd.DataFrame(), _schedule(["2021-02-10"]), "unused.csv")
    assert calls == []
    monkeypatch.setenv("AUTODELPHIRF_POOL_BACKEND", "something_else")
    with pytest.raises(ValueError, match="AUTODELPHIRF_POOL_BACKEND"):
        ref_plan.learn_task_pools(pd.DataFrame(), _schedule(["2021-02-10"]), "unused.csv")


# ------------------------------------------------- stage-2 pruning (experimental, off by default)
def test_stage2_pruning_is_off_by_default():
    assert bv.PRUNE_NONNEGATIVE is False


@pytest.mark.parametrize("seed", range(400))
def test_dominance_rule_never_changes_the_selection(seed):
    """The reference fold over all candidates equals the fold over the candidates _needs_exact keeps,
    for any values within their bounds, including near-ties at the selection tolerance."""
    rng = np.random.default_rng(seed)
    m = int(rng.integers(1, 30))
    base = -rng.random(m) * 10.0 ** rng.integers(-8, 0)
    v = base.copy()
    tie = rng.random(m) < 0.3                        # near-ties: within a few 1e-12 relative steps
    v[tie] = v[rng.integers(0, m, tie.sum())] * (1 + rng.integers(-3, 4, tie.sum()) * 1e-12)
    v[rng.random(m) < 0.3] = rng.random() * 1e-6    # some non-negative
    width = rng.random(m) * np.abs(v) * 10.0 ** rng.integers(-6, 1)
    lower, upper = v - width * rng.random(m), v + width * rng.random(m)
    known = rng.random(m) < 0.2
    lower[known] = upper[known] = v[known]

    def fold(vals, use):
        best, bestc = None, 0.0
        for i in np.flatnonzero(use):
            if vals[i] < bestc - 1e-12 * abs(bestc):
                best, bestc = i, vals[i]
        return best

    need, skip = bv._needs_exact(lower, upper, known)
    assert fold(v, np.ones(m, bool)) == fold(v, ~skip)


@pytest.mark.skipif(not (kernels.AVAILABLE and kernels.HAVE_C_BETAINC), reason="numba / scipy betainc")
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("tau", [0.01, 0.5, 0.99])
def test_pruned_greedy_keeps_the_reference_partitions(seed, tau, monkeypatch):
    geometry, ys = _tasks_problem(seed, n_geo=12, max_rows=30, levels=40)
    n = np.array([len(y) for y in ys])
    labels = np.arange(len(ys)) // 2
    monkeypatch.setattr(bv, "PRUNE_CHECK", True)      # every bound is checked against the exact Delta
    ref_model = ref_bv.ExactPinballRisk(ys, _explicit(geometry), 2.0, representation="sparse")
    want = ref_bv.greedy_merge(labels, _explicit(geometry), lambda m: int(n[m].sum()),
                               lambda sa, scs: ref_bv.exact_delta_batch(ref_model, sa, scs, tau),
                               ref_model.merge_state, ref_model.init_state)
    nbrs = _implicit(geometry)
    model = bv.ExactPinballRisk(ys, nbrs, 2.0, representation="sparse")
    got = bv.greedy_merge(labels, nbrs, lambda m: int(n[m].sum()),
                          lambda sa, scs: bv.exact_delta_batch(model, sa, scs, tau),
                          model.merge_state, model.init_state, scorer=bv.BoundScorer(model, tau))
    assert np.array_equal(got[0], want[0]) and got[1]["merges"] == want[1]["merges"]
    assert got[1]["pair_evaluations"] <= want[1]["pair_evaluations"]


@pytest.mark.skipif(not (kernels.AVAILABLE and kernels.HAVE_C_BETAINC), reason="numba / scipy betainc")
@pytest.mark.parametrize("kappa", [2.0, 0.0])
@pytest.mark.parametrize("tau", [0.01, 0.1, 0.5, 0.9, 0.99])
def test_the_first_tier_bound_never_exceeds_the_exact_delta(tau, kappa):
    """Every pair of pools, over several problems: the bounds (first tier where it decides, else the run
    bound) contain the exact Delta. Without shrinkage (kappa 0) the pools keep their locations' separated
    distributions, and the first tier decides a real share of the pairs whose Delta is >= 0."""
    skipped = total = nonnegative = 0
    for seed in range(6):
        # Pools of hundreds of rows, as in real data: with few rows the order statistic's window spans
        # nearly the whole support and no window bound can separate pools.
        geometry, ys = _tasks_problem(seed, n_geo=12, max_rows=600, levels=40)
        # Locations at different levels, so some merges raise the risk (Delta >= 0).
        shift = {geo: 40.0 * k for k, geo in enumerate(sorted({g for g, _ in geometry.tasks}))}
        ys = [y + shift[geo] for y, (geo, _) in zip(ys, geometry.tasks)]
        nbrs = _implicit(geometry)
        model = bv.ExactPinballRisk(ys, nbrs, kappa, representation="sparse")
        labels = np.arange(len(ys)) // 3
        members = bv._members_by_label(labels)
        states = {l: model.init_state(m) for l, m in members.items()}
        scorer = bv.BoundScorer(model, tau)
        for l, st in states.items():
            scorer.register(l, st)
        ids = np.array(sorted(states), np.int64)
        for a in ids:
            cands = ids[ids != a]
            lower, upper = scorer.bounds_ids(int(a), states[int(a)], cands)
            exact = bv.exact_delta_batch(model, states[int(a)], [states[int(c)] for c in cands], tau)
            assert np.all(lower <= exact) and np.all(exact <= upper)
            skipped += int((np.isinf(upper) & np.isfinite(lower)).sum()); total += len(cands)
            nonnegative += int((exact >= 0).sum())
    if kappa == 0:
        assert nonnegative > 0.1 * total and skipped > 0.1 * nonnegative


# ------------------------------------------------------------- stage-1 merge sequences and heights
def reference_linkage_merges(n, threshold, pairs, values):
    """The reference ``_sparse_complete_linkage`` (dict version) verbatim, recording each merge as
    (kept pool, merged pool, D_CL); returns (merges, final members). Checked against the reference's
    labels in the test below, so it is a faithful copy."""
    import heapq
    admissible = np.isfinite(values) & (values <= threshold) & (pairs[:, 0] != pairs[:, 1])
    neighbours, heap = {}, []
    for (i, j), value in zip(pairs[admissible].tolist(), values[admissible].tolist()):
        if i > j:
            i, j = j, i
        neighbours.setdefault(i, {})[j] = value
        neighbours.setdefault(j, {})[i] = value
        heap.append((value, i, j))
    heapq.heapify(heap)
    members = {i: [i] for i in range(n)}
    merges = []
    while heap:
        value, a, b = heapq.heappop(heap)
        if a not in members or b not in members or neighbours.get(a, {}).get(b) != value:
            continue
        row_a = neighbours.pop(a); row_b = neighbours.pop(b)
        merged = {}
        for c, value_a in row_a.items():
            if c == b:
                continue
            row_c = neighbours[c]
            value_b = row_b.get(c)
            if value_b is None:
                del row_c[a]
                continue
            linkage = max(value_a, value_b)
            merged[c] = linkage
            row_c[a] = linkage
            if linkage != value_a:
                heapq.heappush(heap, (linkage, min(a, c), max(a, c)))
        for c in row_b:
            if c != a:
                neighbours[c].pop(b, None)
        neighbours[a] = merged
        members[a] = members[a] + members.pop(b)
        merges.append((a, b, value))
    return merges, members


def _compiled_merges(n, pairs, values, threshold):
    """The compiled linkage's merge sequence (kept, merged, D_CL) on the admissible pairs, or None."""
    admissible = np.isfinite(values) & (values <= threshold) & (pairs[:, 0] != pairs[:, 1])
    out = cl._compiled_complete_linkage_roots(n, pairs[admissible], values[admissible], merges=True)
    return None if out is None else out[1]


@numba_only
@pytest.mark.parametrize("seed", range(150))
def test_compiled_linkage_merge_sequence_and_heights_equal_the_reference(seed):
    geometry, pairs, values, threshold = _linkage_problem(seed)
    merges, members = reference_linkage_merges(len(geometry.tasks), threshold, pairs, values)
    labels = np.zeros(len(geometry.tasks), int)
    for new_label, key in enumerate(sorted(members, key=lambda k: sorted(geometry.tasks[i] for i in members[k]))):
        labels[members[key]] = new_label
    assert np.array_equal(labels, ref_cl._sparse_complete_linkage(geometry, threshold, pairs, values))  # faithful copy
    got = cl._sparse_complete_linkage(geometry, threshold, pairs, values)
    assert np.array_equal(got, labels)
    if (np.isfinite(values) & (values <= threshold)).any() and len(geometry.tasks) > 1:
        ta, tb, tv = _compiled_merges(len(geometry.tasks), pairs, values, threshold)
        assert list(zip(ta.tolist(), tb.tolist())) == [(a, b) for a, b, _ in merges]
        assert tv.tobytes() == np.array([v for _, _, v in merges], float).tobytes()


# ------------------------------------------------------------------- targeted linkage edge cases
def _both_linkages(tasks, pairs, values, threshold):
    geometry = SimpleNamespace(tasks=tasks)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2); values = np.asarray(values, float)
    want = ref_cl._sparse_complete_linkage(geometry, threshold, pairs, values)
    got = cl._sparse_complete_linkage(geometry, threshold, pairs, values)
    return want, got


def _tasks_n(n):
    return [(f"g{i:03d}", 0) for i in range(n)]


@numba_only
@pytest.mark.parametrize("seed", range(40))
def test_linkage_with_values_one_ulp_apart(seed):
    rng = np.random.default_rng(seed)
    n = 40
    a = rng.integers(0, n, 300); b = rng.integers(0, n, 300)
    key = np.unique(np.minimum(a, b) * n + np.maximum(a, b)); lo, hi = key // n, key % n
    keep = lo != hi; lo, hi = lo[keep], hi[keep]
    base = 0.5
    values = np.array([np.nextafter(base, 1.0) if r < 0.3 else (np.nextafter(base, 0.0) if r < 0.6 else base)
                       for r in rng.random(len(lo))])
    want, got = _both_linkages(_tasks_n(n), np.stack([lo, hi], 1), values, 0.5)
    assert np.array_equal(want, got)


@numba_only
def test_linkage_threshold_boundary_is_inclusive_as_in_the_reference():
    t = 0.3
    want, got = _both_linkages(_tasks_n(4), [[0, 1], [1, 2], [2, 3]], [t, np.nextafter(t, 1.0), t], t)
    assert np.array_equal(want, got)


@numba_only
@pytest.mark.parametrize("seed", range(20))
def test_linkage_does_not_depend_on_pair_order(seed):
    geometry, pairs, values, threshold = _linkage_problem(seed)
    perm = np.random.default_rng(seed).permutation(len(pairs))
    want = ref_cl._sparse_complete_linkage(geometry, threshold, pairs, values)
    assert np.array_equal(cl._sparse_complete_linkage(geometry, threshold, pairs[perm], values[perm]), want)
    assert np.array_equal(ref_cl._sparse_complete_linkage(geometry, threshold, pairs[perm], values[perm]), want)


@numba_only
@pytest.mark.parametrize("n", [2, 50, 400])
def test_linkage_on_a_chain_a_giant_component_and_isolated_tasks(n):
    chain = [[i, i + 1] for i in range(n - 1)]
    want, got = _both_linkages(_tasks_n(n), chain, np.linspace(0.1, 0.2, n - 1), 1.0)
    assert np.array_equal(want, got)
    rng = np.random.default_rng(n)
    giant = [[i, j] for i in range(n // 2) for j in range(i + 1, n // 2) if rng.random() < 0.6]
    vals = rng.integers(0, 4, len(giant)) / 4
    want, got = _both_linkages(_tasks_n(n), giant or np.zeros((0, 2)), vals, 0.6)   # tasks n/2..n isolated
    assert np.array_equal(want, got)


def test_linkage_without_candidates():
    want, got = _both_linkages(_tasks_n(5), np.zeros((0, 2)), np.zeros(0), 1.0)
    assert np.array_equal(want, got)
    want, got = _both_linkages(_tasks_n(5), [[0, 1]], [np.inf], 1.0)       # only an inadmissible pair
    assert np.array_equal(want, got)


# ------------------------------------------------- stage 1 without stored pairs (opt-in best candidate)
def _tied_geometry(seed):
    rng = np.random.default_rng(seed)
    return template_geometry(seed, int(rng.integers(3, 40)), sorted(rng.choice(np.arange(1, 25), 5, replace=False).tolist()),
                             templates=int(rng.integers(1, 4)))


STAGE1_PROBLEMS = [random_geometry(**case) for case in MORE] + [_tied_geometry(seed) for seed in range(8)]


def _pairs_read(g, setup, runs):
    """The admissible pairs implied by the walk runs: read by a search, D finite and <= T_NN."""
    from autodelphirf.revroute.pooling.compact import stage1_best_candidate as bc
    lo, hi, position, task_geo = runs
    n = len(g.tasks)
    i, j = np.triu_indices(n, 1)
    nb = cl.LagNeighbours.from_geometry(g)
    adj = np.full((n, 2), -1, np.int64)
    for t, a in enumerate(nb.adjacent):
        adj[t, :len(a)] = a
    read = (nb.group[i] == nb.group[j]) | (adj[i, 0] == j) | (adj[i, 1] == j)
    read |= (lo[i, task_geo[j]] <= position[j]) & (position[j] <= hi[i, task_geo[j]])
    read |= (lo[j, task_geo[i]] <= position[i]) & (position[i] <= hi[j, task_geo[i]])
    scales, threshold = setup[0], setup[3]
    prof, traj, tlen, tfin, stg = cl._pair_arrays(g)
    d = kernels.pair_distances(i.astype(np.int64), j.astype(np.int64), prof, traj, tlen, tfin, stg, scales["proc"],
                               scales["curve"], scales["stage"], np.inf, np.full(len(i), np.inf))
    keep = read & np.isfinite(d) & (d <= threshold)
    return np.stack([i[keep], j[keep]], 1).astype(np.int64), d[keep]


@numba_only
@pytest.mark.parametrize("problem", range(len(STAGE1_PROBLEMS)))
@pytest.mark.parametrize("workers", [1, 3])
def test_best_candidate_stage1_reads_the_same_pairs_and_merges_as_the_reference(problem, workers):
    from autodelphirf.revroute.pooling.compact import stage1_best_candidate as bc
    make = STAGE1_PROBLEMS[problem]
    ref = ref_cl.search_admissible_pairs(make())
    g = _compact_geometry(make)
    setup = cl._calibrate_and_threshold(g)
    if not len(setup[1]) or not bc.available(g, setup[3]):
        pytest.skip("the opt-in path does not apply (no calibration or T_NN = 0)")
    runs = bc.walk_runs(g, setup, workers)
    pairs, values = _pairs_read(g, setup, runs)
    assert np.array_equal(pairs, ref[4]) and values.tobytes() == ref[5].tobytes()
    want = cl._sparse_complete_linkage(g, setup[3], ref[4], ref[5])
    assert np.array_equal(want, ref_cl._sparse_complete_linkage(make(), ref[3], ref[4], ref[5]))
    root, merges = bc.best_candidate_linkage(g, setup, *runs)
    assert np.array_equal(cl._labels_from_roots(g, root), want)
    compiled = _compiled_merges(len(g.tasks), ref[4], ref[5], setup[3]) if len(ref[4]) else None
    if compiled is not None and len(compiled[0]):
        ta, tb, tv = compiled
        assert [(a, b) for a, b, _ in merges] == list(zip(ta.tolist(), tb.tolist()))
        assert np.array([v for _, _, v in merges], float).tobytes() == tv.tobytes()
    else:
        assert not merges


@numba_only
@pytest.mark.parametrize("problem", range(len(STAGE1_PROBLEMS)))
def test_best_candidate_switch_gives_the_reference_pools(problem, monkeypatch):
    make = STAGE1_PROBLEMS[problem]
    monkeypatch.delenv("AUTODELPHIRF_STAGE1_LINKAGE", raising=False)
    want = cl.sparse_task_pooling(None, 40, prototypes=make())          # the stored-pairs path (tested above)
    monkeypatch.setenv("AUTODELPHIRF_STAGE1_LINKAGE", "best_candidate")
    got = cl.sparse_task_pooling(None, 40, prototypes=make(), workers=2)
    assert np.array_equal(got[1], want[1]) and got[2] == want[2]
    assert np.array_equal(np.asarray(got[3], float), np.asarray(want[3], float), equal_nan=True)


def test_stage1_linkage_switch_rejects_unknown_values(monkeypatch):
    monkeypatch.setenv("AUTODELPHIRF_STAGE1_LINKAGE", "nearest")
    with pytest.raises(ValueError):
        cl.stage1_linkage()
    monkeypatch.delenv("AUTODELPHIRF_STAGE1_LINKAGE")
    assert cl.stage1_linkage() == "pairs"


# ------------------------------------------- selective stage 2 (opt-in: sparse pools initiate merges)
def _selective_reference(labels, nbrs, rows_of, delta_batch, merge_state, init_state, task_episodes, threshold):
    """The reference greedy (revroute.pooling.bv_pinball.greedy_merge) with one change: a pool with at least
    ``threshold`` unique episodes never starts a merge (it stays a candidate). Written plainly, for the test."""
    owner = np.asarray(labels, int).copy()
    members = {int(l): np.flatnonzero(owner == l) for l in np.unique(owner)}
    state = {l: init_state(m) for l, m in members.items()}
    rows = {l: rows_of(m) for l, m in members.items()}
    first = {l: int(m.min()) for l, m in members.items()}
    support = lambda m: len(set(np.concatenate([task_episodes[i] for i in m]).tolist()))
    sup = {l: support(m) for l, m in members.items()}
    next_id = max(members) + 1
    cache, blocked, merges = {}, set(), 0
    while True:
        open_ = [l for l in members if l not in blocked and sup[l] < threshold]
        if not open_:
            break
        a = min(open_, key=lambda l: (rows[l], first[l]))
        cands = sorted(set(owner[np.concatenate([nbrs[i] for i in members[a]] or [np.zeros(0, int)])].tolist()) - {a})
        todo = [c for c in cands if (min(a, c), max(a, c)) not in cache]
        if todo:
            for c, v in zip(todo, delta_batch(state[a], [state[c] for c in todo])):
                cache[(min(a, c), max(a, c))] = float(v)
        best, bestc = None, 0.0
        for c in cands:
            ch = cache[(min(a, c), max(a, c))]
            if ch < bestc - 1e-12 * abs(bestc):
                best, bestc = c, ch
        if best is None:
            blocked.add(a); continue
        new = next_id; next_id += 1
        m = np.sort(np.r_[members.pop(a), members.pop(best)])
        members[new] = m; owner[m] = new
        state[new] = merge_state(state.pop(a), state.pop(best))
        rows[new] = rows.pop(a) + rows.pop(best); first[new] = int(m.min()); first.pop(a); first.pop(best)
        sup[new] = support(m); sup.pop(a); sup.pop(best)
        # pools neighbouring the new pool may now find a merge again
        touched = set(owner[np.concatenate([nbrs[i] for i in m] or [np.zeros(0, int)])].tolist())
        touched |= {l for l, mm in members.items() if len(np.intersect1d(np.concatenate([nbrs[i] for i in mm] or [np.zeros(0, int)]), m))}
        blocked -= touched | {a, best}
        merges += 1
    out = np.zeros(len(owner), int)
    for k, l in enumerate(sorted(members, key=lambda l: first[l])):
        out[members[l]] = k
    return out, merges


def _episode_problem(seed, n_tasks):
    rng = np.random.default_rng(1000 + seed)
    return [np.unique(rng.integers(0, 60, int(rng.integers(0, 25)))).astype(np.int64) + (np.int64(i % 5) << 21)
            for i in range(n_tasks)]


def test_selective_stage2_is_off_by_default(monkeypatch):
    monkeypatch.delenv("AUTODELPHIRF_STAGE2_SELECTIVE", raising=False)
    assert bv.stage2_initiator_episodes() is None
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_SELECTIVE", "1")
    monkeypatch.delenv("AUTODELPHIRF_STAGE2_INITIATOR_EPISODES", raising=False)
    assert bv.stage2_initiator_episodes() == 1440 == bv.DEFAULT_INITIATOR_EPISODES
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_INITIATOR_EPISODES", "720")
    assert bv.stage2_initiator_episodes() == 720
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_INITIATOR_EPISODES", "0")
    with pytest.raises(ValueError):
        bv.stage2_initiator_episodes()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("threshold", [np.inf, 1, 25, 60, 120])
def test_selective_greedy_equals_the_plain_rule(seed, threshold):
    geometry, ys = _tasks_problem(seed, max_rows=15)
    n = np.array([len(y) for y in ys])
    labels = np.arange(len(ys)) // 2
    episodes = _episode_problem(seed, len(ys))
    explicit = _explicit(geometry)
    for tau in (0.1, 0.5, 0.9):
        model = bv.ExactPinballRisk(ys, _implicit(geometry), 2.0)
        got = bv.greedy_merge(labels, _implicit(geometry), lambda m: int(n[m].sum()),
                              lambda sa, scs: bv.exact_delta_batch(model, sa, scs, tau), model.merge_state,
                              model.init_state, initiator=(episodes, threshold))
        rmodel = ref_bv.ExactPinballRisk(ys, explicit, 2.0)
        want = _selective_reference(labels, explicit, lambda m: int(n[m].sum()),
                                    lambda sa, scs: ref_bv.exact_delta_batch(rmodel, sa, scs, tau),
                                    rmodel.merge_state, rmodel.init_state, episodes, threshold)
        assert np.array_equal(got[0], want[0]) and got[1]["merges"] == want[1]
        if threshold == np.inf:     # the reference rule itself
            ref = ref_bv.greedy_merge(labels, explicit, lambda m: int(n[m].sum()),
                                      lambda sa, scs: ref_bv.exact_delta_batch(rmodel, sa, scs, tau),
                                      rmodel.merge_state, rmodel.init_state)
            assert np.array_equal(got[0], ref[0]) and got[1]["merges"] == ref[1]["merges"]


@pytest.mark.skipif(not (kernels.AVAILABLE and kernels.HAVE_C_BETAINC), reason="numba / scipy betainc")
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("workers", [1, 3])
def test_selective_partitions_with_pruning_equal_without(seed, workers, monkeypatch):
    geometry, ys = _tasks_problem(seed, n_geo=12, max_rows=30, levels=40)
    labels = np.arange(len(ys)) // 2
    initiator = (_episode_problem(seed, len(ys)), 40)
    monkeypatch.setattr(bv, "PRUNE_NONNEGATIVE", False)
    want = bv.quantile_adaptive_partitions(labels, ys, _implicit(geometry), 2.0, initiator=initiator)
    monkeypatch.setattr(bv, "PRUNE_NONNEGATIVE", True)
    got = bv.quantile_adaptive_partitions(labels, ys, _implicit(geometry), 2.0, workers=workers, initiator=initiator)
    for tau in want:
        assert np.array_equal(want[tau][0], got[tau][0]) and want[tau][1]["merges"] == got[tau][1]["merges"]


def test_task_episode_keys_count_location_and_date():
    tasks = [("a", 1), ("a", 2), ("b", 1)]
    days = np.array([10, 11, 10, 12, 10, 10], np.int32)
    rows = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    keys = bv.task_episode_keys(tasks, rows, days)
    assert [len(k) for k in keys] == [2, 2, 1]
    assert len(np.unique(np.concatenate(keys))) == 4          # a: 10, 11, 12; b: 10


# ------------------------------------------- stage 2 rescans only newer pools (no pair cache)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_scan_record_greedy_equals_the_reference(seed, representation):
    geometry, ys = _tasks_problem(seed, max_rows=15)
    n = np.array([len(y) for y in ys])
    labels = np.arange(len(ys)) // 2
    for tau in (0.1, 0.5, 0.9):
        rmodel = ref_bv.ExactPinballRisk(ys, _explicit(geometry), 2.0, representation=representation)
        want = ref_bv.greedy_merge(labels, _explicit(geometry), lambda m: int(n[m].sum()),
                                   lambda sa, scs: ref_bv.exact_delta_batch(rmodel, sa, scs, tau),
                                   rmodel.merge_state, rmodel.init_state)
        model = bv.ExactPinballRisk(ys, _implicit(geometry), 2.0, representation=representation)
        got = bv.greedy_merge(labels, _implicit(geometry), lambda m: int(n[m].sum()),
                              lambda sa, scs: bv.exact_delta_batch(model, sa, scs, tau),
                              model.merge_state, model.init_state)
        assert np.array_equal(got[0], want[0]) and got[1]["merges"] == want[1]["merges"]

# ------------------------------------------- stage 2 with memory-mapped stage-1 states (opt-in)
def test_state_dir_is_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("AUTODELPHIRF_STAGE2_STATE_DIR", raising=False)
    assert bv.stage2_state_dir() is None
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_STATE_DIR", str(tmp_path))
    assert bv.stage2_state_dir() == str(tmp_path)
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_STATE_DIR", str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        bv.stage2_state_dir()


def test_mapped_states_are_the_states_byte_for_byte(tmp_path):
    geometry, ys = _tasks_problem(5, n_geo=10, max_rows=30, levels=40)
    model = bv.ExactPinballRisk(ys, _implicit(geometry), 2.0, representation="sparse")
    members = bv._members_by_label(np.arange(len(ys)) // 2)
    mapped, keep = bv._mapped_initial_states(model, members, str(tmp_path))
    assert keep is not None and not list(tmp_path.iterdir())          # anonymous files: nothing left behind
    for l, m in members.items():
        want = model.init_state(m)
        got = mapped[l]
        assert got[0] == want[0]
        for x, y in zip(want[1:5], got[1:5]):
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes() and y.flags.c_contiguous


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("prune", [False, True])
@pytest.mark.parametrize("selective", [False, True])
def test_mapped_states_give_identical_partitions(seed, prune, selective, monkeypatch, tmp_path):
    if prune and not (kernels.AVAILABLE and kernels.HAVE_C_BETAINC):
        pytest.skip("pruning needs numba and scipy's compiled betainc")
    geometry, ys = _tasks_problem(seed, n_geo=10, max_rows=30, levels=40)
    labels = np.arange(len(ys)) // 2
    initiator = (_episode_problem(seed, len(ys)), 40) if selective else None
    monkeypatch.setattr(bv, "PRUNE_NONNEGATIVE", prune)
    monkeypatch.delenv("AUTODELPHIRF_STAGE2_STATE_DIR", raising=False)
    want = bv.quantile_adaptive_partitions(labels, ys, _implicit(geometry), 2.0, initiator=initiator)
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_STATE_DIR", str(tmp_path))
    for workers in (1, 3):
        got = bv.quantile_adaptive_partitions(labels, ys, _implicit(geometry), 2.0, workers=workers, initiator=initiator)
        for tau in want:
            assert np.array_equal(want[tau][0], got[tau][0]) and want[tau][1] == got[tau][1]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("prune", [False, True])
def test_merged_states_in_small_mapped_segments_give_identical_partitions(seed, prune, monkeypatch, tmp_path):
    if prune and not (kernels.AVAILABLE and kernels.HAVE_C_BETAINC):
        pytest.skip("pruning needs numba and scipy's compiled betainc")
    geometry, ys = _tasks_problem(seed, n_geo=10, max_rows=30, levels=40)
    labels = np.arange(len(ys)) // 2
    monkeypatch.setattr(bv, "PRUNE_NONNEGATIVE", prune)
    monkeypatch.delenv("AUTODELPHIRF_STAGE2_STATE_DIR", raising=False)
    want = bv.quantile_adaptive_partitions(labels, ys, _implicit(geometry), 2.0)
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(bv._MappedArena, "SEGMENT", 256)      # a new segment for nearly every merge
    got = bv.quantile_adaptive_partitions(labels, ys, _implicit(geometry), 2.0, workers=2)
    for tau in want:
        assert np.array_equal(want[tau][0], got[tau][0]) and want[tau][1] == got[tau][1]
    assert not list(tmp_path.iterdir())


def test_mapped_arena_keeps_bytes_and_releases_segments(tmp_path):
    geometry, ys = _tasks_problem(2, n_geo=10, max_rows=30, levels=40)
    model = bv.ExactPinballRisk(ys, _implicit(geometry), 2.0, representation="sparse")
    members = list(bv._members_by_label(np.arange(len(ys)) // 2).values())
    arena = bv._MappedArena(str(tmp_path))
    arena.SEGMENT = 1
    st = model.merge_state(model.init_state(members[0]), model.init_state(members[1]))
    got = arena.adopt(7, st)
    assert all(x.tobytes() == y.tobytes() for x, y in zip(st[1:5], got[1:5])) and got[0] == st[0]
    first = arena.current
    arena.adopt(8, model.init_state(members[2]))                     # a new segment
    arena.release(7)
    assert first[0].closed and 7 not in arena.of and arena.current[3] == 1


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.99])
def test_the_sweep_search_only_makes_merges_that_lower_the_risk(tau, monkeypatch):
    """Experimental AUTODELPHIRF_STAGE2_SEARCH=sweep: every merge has Delta < 0, so the summed risk
    J = sum_P n_P R_P(P) falls below the starting pools'; the switch reaches the quantile partitions."""
    geometry, ys = _tasks_problem(3, n_geo=12, max_rows=60, levels=40)
    nbrs = _implicit(geometry)
    model = bv.ExactPinballRisk(ys, nbrs, 2.0, representation="sparse")
    n = np.array([len(y) for y in ys])
    labels = np.arange(len(ys))

    def J(part):
        return sum(n[m].sum() * bv.exact_own_risk(model, model.init_state(m), tau)
                   for m in bv._members_by_label(part).values() if n[m].sum())
    part, stats = bv.sweep_merge(labels, nbrs, model, tau)
    assert stats["merges"] > 0 and part.max() + 1 == len(labels) - stats["merges"]
    assert J(part) < J(labels)
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_SEARCH", "sweep")
    got = bv.quantile_adaptive_partitions(labels, ys, nbrs, 2.0, taus=(tau,))
    assert np.array_equal(got[tau][0], part)
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_SEARCH", "nope")
    with pytest.raises(ValueError, match="STAGE2_SEARCH"):
        bv.quantile_adaptive_partitions(labels, ys, nbrs, 2.0, taus=(tau,))


def _tolerance_problem(seed=3):
    geometry, ys = _tasks_problem(seed, n_geo=12, max_rows=60, levels=40)
    rng = np.random.default_rng(seed)
    days = [np.sort(rng.choice(400, len(y), replace=False)) for y in ys]
    return geometry, ys, days


def test_the_tolerance_standard_error_matches_a_direct_cluster_computation():
    geometry, ys, days = _tolerance_problem()
    nbrs = _implicit(geometry)
    model = bv.ExactPinballRisk(ys, nbrs, 2.0, representation="sparse")
    rows = []
    start = 0
    for y in ys:
        rows.append(np.arange(start, start + len(y))); start += len(y)
    clusters = bv.task_row_clusters(geometry.tasks, rows, np.concatenate(days), 28)
    tau = 0.25
    a = np.array([i for i, y in enumerate(ys) if len(y)][:3]); b = np.array([i for i, y in enumerate(ys) if len(y)][3:5])
    xa, xb, xm = 0.1, -0.3, 0.05
    rho = lambda u: u * (tau - (u < 0))
    d, keys = [], []
    for members, x in ((a, xa), (b, xb)):
        for t in members:
            d += list(rho(ys[t] - xm) - rho(ys[t] - x))
            keys += [(geometry.tasks[t][0], int(day) // 28) for day in days[t]]
    d = np.array(d); e = d - d.mean()
    sums = {}
    for k, v in zip(keys, e):
        sums[k] = sums.get(k, 0.0) + v
    S = np.array(list(sums.values()))
    want = np.sqrt((S ** 2).sum() * len(S) / (len(S) - 1)) / len(d)
    got, same = bv.delta_evidence(model, clusters, a, b, xa, xb, xm, tau)
    assert got == pytest.approx(want, rel=1e-12) and got > 0 and not same
    assert bv.delta_evidence(model, clusters, a, b, xa, np.inf, xm, tau) == (0.0, False)


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.99])
def test_the_tolerance_merges_more_and_reduces_to_the_sweep_at_zero(tau, monkeypatch):
    """Experimental AUTODELPHIRF_STAGE2_TOLERANCE: z = 0 gives the plain sweep; z > 0 also merges pairs
    with 0 <= Delta < z SE, so there are fewer pools; the switch reaches the quantile partitions."""
    geometry, ys, days = _tolerance_problem()
    nbrs = _implicit(geometry)
    model = bv.ExactPinballRisk(ys, nbrs, 2.0, representation="sparse")
    rows, start = [], 0
    for y in ys:
        rows.append(np.arange(start, start + len(y))); start += len(y)
    clusters = bv.task_row_clusters(geometry.tasks, rows, np.concatenate(days), 28)
    labels = np.arange(len(ys))
    plain, plain_stats = bv.sweep_merge(labels, nbrs, model, tau)
    zero, zero_stats = bv.sweep_merge(labels, nbrs, model, tau, tolerance=(0.0, clusters))
    assert np.array_equal(plain, zero) and zero_stats == plain_stats
    wide, stats = bv.sweep_merge(labels, nbrs, model, tau, tolerance=(3.0, clusters))
    assert stats["tolerated_merges"] > 0 and wide.max() < plain.max()
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_SEARCH", "sweep")
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_TOLERANCE", "3")
    got = bv.quantile_adaptive_partitions(labels, ys, nbrs, 2.0, taus=(tau,), row_clusters=clusters)
    assert np.array_equal(got[tau][0], wide)
    with pytest.raises(ValueError, match="row clusters"):
        bv.quantile_adaptive_partitions(labels, ys, nbrs, 2.0, taus=(tau,))
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_SEARCH", "greedy")
    with pytest.raises(ValueError, match="STAGE2_SEARCH=sweep"):
        bv.quantile_adaptive_partitions(labels, ys, nbrs, 2.0, taus=(tau,), row_clusters=clusters)
    for bad in ("-1", "x"):
        monkeypatch.setenv("AUTODELPHIRF_STAGE2_TOLERANCE", bad)
        with pytest.raises(ValueError, match="STAGE2_TOLERANCE"):
            bv.quantile_adaptive_partitions(labels, ys, nbrs, 2.0, taus=(tau,), row_clusters=clusters)


def test_the_tolerance_merges_identical_pools_that_the_plain_sweep_leaves_apart():
    """All-zero revisions (e.g. the lags just before the target): Delta = SE = 0, so the strict risk rule
    never merges the tasks, the tolerance does; a task without rows still stays alone."""
    tasks = [(f"{g:05d}", 30) for g in range(6)]
    k = len(tasks)
    geometry = ref_cl.SparseTaskGeometry(tasks, np.zeros((k, 2)), [np.zeros(3)] * k, np.zeros(k))
    ys = [np.zeros(8) for _ in range(5)] + [np.zeros(0)]
    nbrs = _implicit(geometry)
    model = bv.ExactPinballRisk(ys, nbrs, 2.0, representation="sparse")
    rows, start = [], 0
    for y in ys:
        rows.append(np.arange(start, start + len(y))); start += len(y)
    clusters = bv.task_row_clusters(tasks, rows, np.arange(start), 28)
    labels = np.arange(k)
    plain, _ = bv.sweep_merge(labels, nbrs, model, 0.5)
    assert plain.max() + 1 == k
    tol, stats = bv.sweep_merge(labels, nbrs, model, 0.5, tolerance=(1.0, clusters))
    assert stats["tie_merges"] == 4 and len(np.unique(tol[:5])) == 1 and tol[5] != tol[0]


@pytest.mark.parametrize("tau", [0.1, 0.9])
def test_the_tolerance_merges_pools_whose_rows_cannot_tell_them_apart(tau):
    """At a quantile near the edge of the zero atom, the shrunk reference CDFs of two all-zero tasks
    (different neighbours) give Delta > 0 while every row's loss is unchanged by the merge (SE = 0): the
    tolerance merges them; a task with a nonzero row is still told apart."""
    tasks = [(f"{g:05d}", 30) for g in range(4)] + [(f"{g:05d}", 31) for g in range(4)]
    k = len(tasks)
    geometry = ref_cl.SparseTaskGeometry(tasks, np.zeros((k, 2)), [np.zeros(3)] * k, np.zeros(k))
    ys = [np.zeros(2)] * 4 + [np.r_[np.zeros(20), 0.4, 0.5], np.r_[np.zeros(20), -0.3, 0.6],
                              np.r_[np.zeros(20), 0.2], np.r_[np.zeros(20), 0.7, -0.1]]
    nbrs = _implicit(geometry)
    model = bv.ExactPinballRisk(ys, nbrs, 5.0, representation="sparse")
    rows, start = [], 0
    for y in ys:
        rows.append(np.arange(start, start + len(y))); start += len(y)
    clusters = bv.task_row_clusters(tasks, rows, np.arange(start), 28)
    sa, sb = model.init_state(np.array([0])), model.init_state(np.array([1]))
    assert bv.exact_delta_batch(model, sa, [sb], tau)[0] > 0      # the plain sweep and the SE test keep them apart
    xm = bv._quantile_value(model, model.merge_state(sa, sb), tau)
    se, same = bv.delta_evidence(model, clusters, np.array([0]), np.array([1]),
                                 bv._quantile_value(model, sa, tau), bv._quantile_value(model, sb, tau), xm, tau)
    assert same and se == 0.0
    se, same = bv.delta_evidence(model, clusters, np.array([0]), np.array([4]),
                                 bv._quantile_value(model, sa, tau), 0.45, 0.45, tau)
    assert not same
    tol, stats = bv.sweep_merge(np.arange(k), nbrs, model, tau, tolerance=(1.0, clusters))
    assert len(np.unique(tol[:4])) == 1 and stats["indistinguishable_merges"] > 0
