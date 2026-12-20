"""RevRoute pooling: the shared contract (``revroute.pooling.shared``), each backend against it, and the
two backends against each other. File-level equivalence of the backends end to end:
``test_compact_exact_pooling.test_learn_task_pools_files_equal_the_reference``."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import autodelphirf.revroute.pooling as pooling
from autodelphirf.revroute.pooling import bv_pinball as ref_bv, clustering as ref_cl, geometry as ref_geo
from autodelphirf.revroute.pooling import plan as ref_plan
from autodelphirf.revroute.pooling.compact import bv_pinball as cmp_bv, clustering as cmp_cl
from autodelphirf.revroute.pooling.compact import geometry as cmp_geo, plan as cmp_plan
from autodelphirf.revroute.pooling.compact.chunks import PreparedChunks
from autodelphirf.revroute.pooling.shared import bv_pinball as sh_bv, clustering as sh_cl
from autodelphirf.revroute.pooling.shared import geometry as sh_geo, plan as sh_plan

ROOT = Path(pooling.__file__).parent
TARGET_LAG = 8


def _imports(path: Path) -> set[str]:
    """Pooling modules a source file imports (relative imports resolved within the package)."""
    package = path.parent.relative_to(ROOT).parts
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = list(package[:len(package) - (node.level - 1)]) if node.level > 1 else list(package)
            if node.level - 1 > len(package):
                continue      # above revroute.pooling: autodelphirf.core and friends
            target = base + (node.module.split(".") if node.module else [])
            if node.module is None:     # ``from . import x``: x is a module
                found.update(".".join(target + [a.name]) for a in node.names)
            elif (ROOT.joinpath(*target).is_dir() and
                  all((ROOT.joinpath(*target) / f"{a.name}.py").exists() for a in node.names)):
                found.update(".".join(target + [a.name]) for a in node.names)   # ``from .pkg import mod``
            else:
                found.add(".".join(target))
    return found


# ------------------------------------------------------------------------------- shared contract
def test_shared_imports_neither_backend():
    for path in (ROOT / "shared").glob("*.py"):
        for module in _imports(path):
            assert module.startswith("shared"), (path.name, module)


def test_compact_imports_no_reference_module():
    for path in (ROOT / "compact").glob("*.py"):
        for module in _imports(path):
            assert module.startswith(("compact", "shared")), (path.name, module)


def test_the_reference_reaches_compact_only_through_the_public_dispatch():
    for path in ROOT.glob("*.py"):
        compact_imports = [m for m in _imports(path) if m.startswith("compact")]
        if path.name == "plan.py":
            assert compact_imports == ["compact.plan"]
        else:
            assert compact_imports == [], path.name


@pytest.mark.parametrize("names, modules", [
    (["EpisodeSummaryCache", "_robust_scale", "_summarize_episode"], (ref_geo, cmp_geo, sh_geo)),
    (["SparseTaskGeometry", "structural_candidates", "cross_location_valley_search", "_dense_complete_linkage",
      "_equal_value_complete_linkage", "DENSE_LINKAGE_MAX_TASKS"], (ref_cl, cmp_cl, sh_cl)),
    (["QUANTILE_LEVELS", "revision_targets", "round_targets", "pooled_kappa", "exact_delta_batch",
      "exact_own_risk"], (ref_bv, cmp_bv, sh_bv)),
])
def test_both_backends_use_the_shared_objects(names, modules):
    for name in names:
        assert len({id(getattr(m, name)) for m in modules}) == 1, name


def test_pool_backend_validation(monkeypatch):
    monkeypatch.delenv("AUTODELPHIRF_POOL_BACKEND", raising=False)
    assert sh_plan.pool_backend() == "reference"
    monkeypatch.setenv("AUTODELPHIRF_POOL_BACKEND", "compact_exact")
    assert sh_plan.pool_backend() == "compact_exact"
    monkeypatch.setenv("AUTODELPHIRF_POOL_BACKEND", "other")
    with pytest.raises(ValueError, match="'reference' or 'compact_exact'"):
        sh_plan.pool_backend()


def _schedule(origins, days=20):
    return pd.DataFrame({"test_date": pd.to_datetime(origins), "target_lag": TARGET_LAG, "training_days": days,
                         "testing_days": 7, "target_column": "log_value_target_7dav"})


def test_learn_pools_runs_any_backend_and_passes_its_extras(tmp_path):
    """A fake backend: one location, two lags. ``learn_pools`` skips an origin without pools, passes the
    backend's partition options, and writes its summary fields after the credibility fields."""
    seen = []

    def stage1(prepared, item, cutoff, workers, cache):
        if cutoff == pd.Timestamp("2021-01-08"):
            return None
        ys = [np.array([0.0, 0.1, 0.2]), np.array([0.05, 0.3])]
        return sh_plan.OriginPools(tasks=[("a", 0), ("a", 1)], labels=np.array([0, 1]), threshold=0.5, ys=ys,
                                   nbrs=[np.array([1]), np.array([0])], lag_groups=np.array([0, 1]),
                                   partition_options={"flag": cutoff.day}, summary={"backend_note": 7.0})

    def partitions(labels, ys, nbrs, kappa, *, workers, flag):
        seen.append(flag)
        return {tau: (np.asarray(labels), {}) for tau in sh_bv.QUANTILE_LEVELS}

    backend = sh_plan.PoolingBackend(stage1=stage1, credibility=ref_bv.cdf_credibility, partitions=partitions)
    sh_plan.learn_pools(None, _schedule(["2021-01-08", "2021-01-15"]), tmp_path / "revroute_pools.csv", backend)
    assert seen == [15]
    pools = pd.read_csv(tmp_path / sh_plan.QUANTILE_POOLS_FILE)
    assert pools.fold.unique().tolist() == [2] and sorted(pools.tau.unique()) == list(sh_bv.QUANTILE_LEVELS)
    assert list(pools.columns) == ["fold", "cutoff", "geo_value", "lag", "pool", "threshold", "tau"]
    summary = pd.read_csv(tmp_path / "revroute_pool_summary.csv")
    columns = list(summary.columns)
    assert columns.index("backend_note") == columns.index("kappa_full_borrowing") + 1
    assert summary.pool_rule.tolist() == ["quantile_adaptive"]


# ------------------------------------------------------------------------- each backend, and both
def _triangle(seed=3, n_geo=6, days=45):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_geo):
        for d in pd.date_range("2021-01-01", periods=days):
            final = rng.normal(1.0, 0.3)
            for lag in range(TARGET_LAG + 2):
                rows.append({"geo_value": f"{g:05d}", "reference_date": d, "report_date": d + pd.Timedelta(days=lag),
                             "lag": lag, "log_value_7dav": final - rng.exponential(0.2) * np.exp(-lag / 3),
                             "log_value_target_7dav": final, "target_date": d + pd.Timedelta(days=TARGET_LAG),
                             "genuine_event": bool(rng.random() > 0.2)})
    return pd.DataFrame(rows)


def _item(origin="2021-02-05"):
    return next(_schedule([origin]).itertuples(index=False)), pd.Timestamp(origin)


def test_reference_stage1_gives_explicit_structural_candidates():
    item, cutoff = _item()
    origin = ref_plan._reference_stage1(_triangle(), item, cutoff, 1, ref_geo.EpisodeSummaryCache())
    assert isinstance(origin, sh_plan.OriginPools) and origin.partition_options == {} and origin.summary == {}
    assert all(isinstance(n, np.ndarray) for n in origin.nbrs)
    assert len(origin.tasks) == len(origin.labels) == len(origin.ys) == len(origin.nbrs) == len(origin.lag_groups)


def test_compact_stage1_gives_implicit_candidates_and_its_options(monkeypatch):
    monkeypatch.delenv("AUTODELPHIRF_STAGE2_SELECTIVE", raising=False)
    item, cutoff = _item()
    origin = cmp_plan._compact_stage1(_triangle(), item, cutoff, 1, cmp_geo.EpisodeSummaryCache())
    assert isinstance(origin.nbrs, cmp_cl.LagNeighbours)
    assert origin.partition_options == {"initiator": None} and origin.summary == {}


@pytest.mark.parametrize("chunked, workers", [(False, 1), (True, 1), (True, 3)])
def test_the_backends_give_the_same_stage1(tmp_path, chunked, workers):
    """Chunked: the location chunks summarized one at a time or in ``workers`` processes."""
    frame = _triangle()
    item, cutoff = _item()
    want = ref_plan._reference_stage1(frame, item, cutoff, 1, ref_geo.EpisodeSummaryCache())
    prepared = frame
    if chunked:
        for geo_value, rows in frame.groupby("geo_value"):
            rows.to_csv(tmp_path / f"{geo_value}.csv.gz", index=False)

        def transform(f):
            for c in ("reference_date", "report_date", "target_date"):
                f[c] = pd.to_datetime(f[c])
            return f
        prepared = PreparedChunks(tmp_path, files_per_chunk=2, transform=transform)
    got = cmp_plan._compact_stage1(prepared, item, cutoff, workers, cmp_geo.EpisodeSummaryCache())
    assert got.tasks == want.tasks
    assert np.isclose(got.threshold, want.threshold, rtol=1e-12, atol=1e-12)
    assert np.array_equal(got.labels, want.labels) and np.array_equal(got.lag_groups, want.lag_groups)
    for a, b in zip(got.ys, want.ys):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    for u in range(len(want.nbrs)):
        assert np.array_equal(got.nbrs[u], want.nbrs[u])


def test_the_public_entry_dispatches_by_backend(tmp_path, monkeypatch):
    frame = _triangle()
    schedule = _schedule(["2021-02-05", "2021-02-12"])
    files = {}
    for backend in ("reference", "compact_exact"):
        monkeypatch.setenv("AUTODELPHIRF_POOL_BACKEND", backend)
        out = tmp_path / backend; out.mkdir()
        ref_plan.learn_task_pools(frame, schedule, out / "revroute_pools.csv")
        files[backend] = [(out / f).read_bytes() for f in (sh_plan.QUANTILE_POOLS_FILE, "revroute_pool_summary.csv")]
    assert files["reference"] == files["compact_exact"]


def test_a_large_problem_suggests_numba_before_pooling_starts(tmp_path, monkeypatch, capsys):
    """Without Numba acceleration, the upper-bound hint precedes Stage 1, once per process."""
    from autodelphirf.revroute.pooling.shared import _merge_kernels
    monkeypatch.setattr(_merge_kernels, "AVAILABLE", False)
    monkeypatch.setattr(sh_bv, "_SUGGESTED", False)
    lags = TARGET_LAG + 1
    locations = -(-sh_bv.NUMBA_SUGGEST_TASKS // lags)
    frame = pd.DataFrame({"geo_value": [f"{i:05d}" for i in range(locations)]})
    schedule = _schedule(["2021-01-08"])
    assert sh_plan.estimated_tasks(frame, schedule) == locations * lags
    chunked = type("Chunks", (), {"files": [Path(f"{i}.csv") for i in range(locations)]})()
    assert sh_plan.estimated_tasks(chunked, schedule) == locations * lags
    assert sh_plan.estimated_tasks(frame.head(1), schedule) < sh_bv.NUMBA_SUGGEST_TASKS

    hints_before_stage1 = []

    def stage1(prepared, item, cutoff, workers, cache):
        hints_before_stage1.append(capsys.readouterr().out)
        return None

    backend = sh_plan.PoolingBackend(stage1=stage1, credibility=ref_bv.cdf_credibility, partitions=None)
    with pytest.raises(ValueError, match="could not learn"):      # the fake Stage 1 pools nothing
        sh_plan.learn_pools(frame, schedule, tmp_path / "a" / "revroute_pools.csv", backend)
    assert len(hints_before_stage1) == 1
    first_hint = hints_before_stage1[0]
    assert "up to" in first_hint
    assert "Numba acceleration is not available" in first_hint
    assert "numba is not installed" not in first_hint
    with pytest.raises(ValueError, match="could not learn"):      # the fake Stage 1 pools nothing
        sh_plan.learn_pools(frame, schedule, tmp_path / "b" / "revroute_pools.csv", backend)
    assert hints_before_stage1 == [first_hint, ""]         # once per process

    monkeypatch.setattr(sh_bv, "_SUGGESTED", False)
    assert not sh_bv.suggest_numba(frame.head(1).shape[0] * lags, estimated=True)
    monkeypatch.setattr(_merge_kernels, "AVAILABLE", True)
    assert not sh_bv.suggest_numba(10 * sh_bv.NUMBA_SUGGEST_TASKS)
    assert capsys.readouterr().out == ""


def test_a_long_origin_prints_where_its_pooling_time_went(tmp_path, monkeypatch, capsys):
    """Origins slower than TIMING_SECONDS add one line: stage 1, credibility, stage 2 with its state setup and
    every quantile's time and merges, and peak memory. The pool files are the same as without it."""
    frame = _triangle()
    schedule = _schedule(["2021-02-05", "2021-02-12"])
    monkeypatch.setenv("AUTODELPHIRF_POOL_BACKEND", "compact_exact")
    files = {}
    for timing_seconds in (float("inf"), 0.0):
        monkeypatch.setattr(sh_plan, "TIMING_SECONDS", timing_seconds)
        out = tmp_path / str(timing_seconds); out.mkdir()
        capsys.readouterr()
        ref_plan.learn_task_pools(frame, schedule, out / "revroute_pools.csv")
        printed = capsys.readouterr().out
        files[timing_seconds] = [(out / f).read_bytes()
                                 for f in (sh_plan.QUANTILE_POOLS_FILE, "revroute_pool_summary.csv")]
        lines = [line for line in printed.splitlines() if line.startswith("RevRoute pooling time at")]
        if timing_seconds:
            assert lines == []
            continue
        assert lines and lines[-1].startswith("RevRoute pooling time at 2021-02-12: stage 1 ")
        assert "credibility" in lines[-1] and "state setup" in lines[-1] and "peak memory" in lines[-1]
        assert all(f"q{tau:g} " in lines[-1] for tau in sh_bv.QUANTILE_LEVELS)
    assert files[float("inf")] == files[0.0]


def test_the_timing_line_without_per_quantile_stats():
    """A backend whose partitions carry no timings still gets the stage-level line."""
    line = sh_plan.stage_timing(pd.Timestamp("2021-06-01"), 30.0, 1.0, 7200.0, {0.5: {"merges": 3}})
    assert line.startswith("RevRoute pooling time at 2021-06-01: stage 1 30 s, credibility 1 s, stage 2 120.0 min; ")
    assert "peak memory" in line and "[" not in line


def test_chunk_summaries_in_parallel_equal_the_serial_ones(tmp_path):
    frame = _triangle()
    for geo_value, rows in frame.groupby("geo_value"):
        rows.to_csv(tmp_path / f"{geo_value}.csv.gz", index=False)

    def transform(f):
        for c in ("reference_date", "report_date", "target_date"):
            f[c] = pd.to_datetime(f[c])
        return f
    prepared = PreparedChunks(tmp_path, files_per_chunk=1, transform=transform)
    assert len(prepared) == frame.geo_value.nunique() == len(list(prepared.chunks()))
    item, cutoff = _item()
    options = dict(target_column=str(item.target_column), value_column=cmp_plan.provisional_column(item.target_column),
                   train_genuine_events_only=True)
    serial = cmp_plan.chunk_summaries(prepared, cutoff, int(item.training_days), TARGET_LAG, None, options)
    parallel = cmp_plan.chunk_summaries(prepared, cutoff, int(item.training_days), TARGET_LAG, None, options,
                                        workers=3)

    def same(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray):
            return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.tobytes() == b.tobytes() \
                and a.shape == b.shape
        if isinstance(a, (pd.DataFrame, pd.Series)):
            return a.equals(b)
        return a == b or (a != a and b != b)
    assert len(serial) == len(parallel) and all(same(a, b) for a, b in zip(serial, parallel))


def test_skipping_stage1_starts_stage2_from_single_tasks(monkeypatch):
    item, cutoff = _item()
    with_stage1 = cmp_plan._compact_stage1(_triangle(), item, cutoff, 1, cmp_geo.EpisodeSummaryCache())
    monkeypatch.setenv("AUTODELPHIRF_STAGE1", "skip")

    def no_stage1(*args, **kwargs):
        raise AssertionError("stage 1 ran although it is skipped")
    for name in ("search_admissible_bits", "search_admissible_pairs", "calibrate_sparse_scales",
                 "coherence_preserving_pools"):
        monkeypatch.setattr(cmp_cl, name, no_stage1)
    # nor its features: no episode summaries (splines, profiles, curves) or task medians
    monkeypatch.setattr(cmp_geo, "_task_medians", no_stage1)
    monkeypatch.setattr(cmp_geo.EpisodeSummaryCache, "populate", no_stage1)
    skipped = cmp_plan._compact_stage1(_triangle(), item, cutoff, 1, cmp_geo.EpisodeSummaryCache())
    assert np.array_equal(skipped.labels, np.arange(len(skipped.tasks))) and skipped.threshold == 0.0
    assert skipped.tasks == with_stage1.tasks and len(np.unique(with_stage1.labels)) < len(skipped.tasks)
    assert all(np.array_equal(a, b) for a, b in zip(skipped.ys, with_stage1.ys))
    assert all(np.array_equal(skipped.nbrs[u], with_stage1.nbrs[u]) for u in range(len(skipped.tasks)))


def test_the_tolerance_switch_hands_row_clusters_to_stage2(monkeypatch):
    item, cutoff = _item()
    plain = cmp_plan._compact_stage1(_triangle(), item, cutoff, 1, cmp_geo.EpisodeSummaryCache())
    assert "row_clusters" not in plain.partition_options and "stage2_tolerance" not in plain.summary
    monkeypatch.setenv("AUTODELPHIRF_STAGE2_TOLERANCE", "1")
    got = cmp_plan._compact_stage1(_triangle(), item, cutoff, 1, cmp_geo.EpisodeSummaryCache())
    clusters = got.partition_options["row_clusters"]
    assert len(clusters) == sum(len(y) for y in got.ys)
    assert got.summary["stage2_tolerance"] == 1.0 and got.summary["stage2_tolerance_block_days"] == 28.0
