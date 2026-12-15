"""One origin's DelphiRF pool fits in batches, each R process loading only its tasks' rows (county mode).

``train_delphirf.R`` normally loads the whole prepared triangle in one R process. For a dataset with many
locations that is tens of GB. Here the per-quantile pool fits of one origin (``--fold k``) are split into
batches by a row budget. Each batch gets its own prepared folder holding only the rows of its tasks --
copied as verbatim text lines from the prepared files, so R reads exactly the same values -- and runs the
unchanged R script with batch flags (see the header of ``train_delphirf.R``). The batches' raw outputs are
assembled once with the same assembly R uses (``assemble_delphirf_parts.R``). Forecasts are identical to the
one-process fit.

Planning reads the prepared files (``PREP_WORKERS`` processes, one file each at a time). For each task
(location, lag) it counts the training and test rows of this origin exactly as ``train_delphirf.R`` selects
them, and it groups each quantile's pools into
fits as R does: a fit is a distinct set of learned members; a test task missing from a quantile's partition
is served by the pool of the same location's nearest lag (first row on ties), or of the nearest lag overall
for a new location. A fit loads its members and the tasks it serves. A fit with fewer than 10 member
training rows may widen to every row at its tasks' lags (R's rule), so it also loads every task at those
lags; one that may widen to all rows goes to a batch that loads everything. The calendar indicators that
never vary over the triangle's genuine rows are screened here once, as R would over the whole triangle.

After assembly, every test row of the origin must be forecast, recorded as dropped, or belong to a fit
recorded as failed; otherwise the run stops. The batch folder is then removed.
"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..core.io import triangle_files
from ..core.resources import resource_path

#: R's rule: a fit with fewer member training rows widens to its lags.
MIN_FIT_ROWS = 10
#: Processes that scan the prepared files and write the batch inputs (one file each at a time).
PREP_WORKERS = 4
#: gzip level of the batch input files: R reads their text, which is the same at any level.
BATCH_INPUT_GZIP_LEVEL = 1
REVROUTE = "RevRoute DelphiRF"
_CALENDAR = re.compile(r"_(ref|issue)$")


def _flag(command, name, default=None):
    return command[command.index(name) + 1] if name in command else default


def read_lines(path: Path) -> list[str]:
    """A text file's lines (gzipped or not), without line endings: the header and one line per row."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines


def eligible(command, schedule: pd.DataFrame, method_labels: dict, pools, prepared_dir, *,
             model_mode: str, unresolved_only: bool, issued_forecasts) -> bool:
    """Batched fitting applies: one training origin of RevRoute DelphiRF alone with per-quantile pools,
    prepared as CSV files."""
    if pools is None or set(method_labels.values()) != {REVROUTE} or model_mode != "train":
        return False
    if unresolved_only or issued_forecasts is not None or "fold_id" not in schedule or len(schedule) != 1:
        return False
    files = triangle_files(Path(prepared_dir))
    if not files or any(not (p.name.endswith(".csv") or p.name.endswith(".csv.gz")) for p in files):
        return False
    return "tau" in pd.read_csv(pools, nrows=0).columns


class _Origin:
    """The schedule row R fits with ``--fold k``, and its training and test windows."""

    def __init__(self, schedule_path: Path, fold: int):
        schedule = pd.read_csv(schedule_path, parse_dates=["test_date"])
        schedule = schedule.sort_values("test_date", kind="stable").reset_index(drop=True)
        row = schedule.iloc[fold - 1]
        self.fold, self.cutoff = fold, pd.Timestamp(row.test_date)
        testing_days = row.get("testing_days")
        if testing_days is not None and np.isfinite(testing_days):
            self.next_cutoff = self.cutoff + pd.Timedelta(days=int(testing_days))
        elif fold < len(schedule):
            self.next_cutoff = pd.Timestamp(schedule.test_date.iloc[fold])
        else:
            self.next_cutoff = pd.Timestamp(row.experiment_end_date)
        self.training_days = int(row.training_days)
        self.target_column = str(row.target_column)


def _scan_file(path: Path, origin: _Origin, genuine_training: bool, genuine_testing: bool, weekday_groups: dict):
    """One prepared file: per task (all rows, training rows, test rows), in first-seen order; per calendar
    indicator, at most two distinct non-missing values over its genuine rows; and the releases the
    adaptive scale is measured from (see ``scale_releases``)."""
    d = pd.read_csv(path, dtype={"geo_value": str, "value_raw": str}, low_memory=False)
    # The location of a file without a geo_value column, as train_delphirf.R names it.
    file_geo = path.name.rsplit(".", 1)[0]
    has_geo = "geo_value" in d
    if not has_geo:
        d["geo_value"] = path.name.split(".")[0]
    report = pd.to_datetime(d["report_date"]); target = pd.to_datetime(d["target_date"])
    finite = np.isfinite(pd.to_numeric(d["value_7dav"], errors="coerce").to_numpy(float))
    genuine = d["genuine_event"].astype("boolean").fillna(False).to_numpy(bool) \
        if "genuine_event" in d else np.zeros(len(d), bool)
    tr = ((report < origin.next_cutoff) & (report <= origin.cutoff) & (target <= origin.cutoff)
          & (target > origin.cutoff - pd.Timedelta(days=origin.training_days))
          & d[origin.target_column].notna()).to_numpy() & finite
    te = ((report >= origin.cutoff) & (report < origin.next_cutoff)).to_numpy() & finite
    if genuine_training:
        tr &= genuine
    if genuine_testing:
        te &= genuine
    counts = pd.DataFrame({"g": d["geo_value"].astype(str).to_numpy(), "l": d["lag"].astype(int).to_numpy(),
                           "tr": tr.astype(np.int64), "te": te.astype(np.int64)}) \
        .groupby(["g", "l"], sort=False).agg(n=("tr", "size"), tr=("tr", "sum"), te=("te", "sum"))
    tasks = [((str(g), int(lag)), int(n), int(a), int(b)) for (g, lag), n, a, b in
             zip(counts.index, counts["n"].to_numpy(), counts["tr"].to_numpy(), counts["te"].to_numpy())]
    g_rows = d[genuine]
    columns = {c: g_rows[c] for c in d.columns if _CALENDAR.search(c)}
    for group, members in (weekday_groups or {}).items():
        for axis in ("ref", "issue"):
            sources = [f"{m}_{axis}" for m in members]
            if all(s in g_rows for s in sources):
                block = g_rows[sources].apply(pd.to_numeric, errors="coerce")
                columns[f"{group}_{axis}"] = (block.sum(axis=1, min_count=len(sources)) > 0).astype(float) \
                    .where(block.notna().all(axis=1))
    # Two distinct values decide that an indicator varies; the first two of each file are enough.
    values = {c: pd.to_numeric(v, errors="coerce").dropna().unique().tolist()[:2] for c, v in columns.items()}
    released = genuine & (report <= origin.cutoff).to_numpy()
    scale_rows = pd.DataFrame({
        "geo_value": d.loc[released, "geo_value"].astype(str).to_numpy() if has_geo else file_geo,
        "value_raw": d.loc[released, "value_raw"].to_numpy() if "value_raw" in d else np.nan})
    return tasks, values, scale_rows


def _scan(files, origin: _Origin, genuine_training: bool, genuine_testing: bool, weekday_groups: dict,
          workers: int = 1):
    """Per task: all rows, training rows and test rows of this origin; per lag: tasks; and the calendar
    indicators constant over the genuine rows of every file."""
    rows, train, test = defaultdict(int), defaultdict(int), defaultdict(int)
    tasks_at_lag = defaultdict(set)
    seen = {}               # calendar column -> set of distinct non-missing values (at most 2 kept)
    scale_frames = []
    args = (origin, genuine_training, genuine_testing, weekday_groups)
    for tasks, values, scale_rows in _map_files(_scan_file, files, args, workers):
        scale_frames.append(scale_rows)
        for k, n, a, b in tasks:
            rows[k] += n; train[k] += a; test[k] += b
            tasks_at_lag[k[1]].add(k)
        for c, v in values.items():
            s = seen.setdefault(c, set())
            if len(s) < 2:
                s.update(v)
    constant = sorted(c for c, s in seen.items() if len(s) < 2)
    return rows, train, test, tasks_at_lag, constant, pd.concat(scale_frames, ignore_index=True)


def _map_files(function, files, args, workers: int):
    """``function(path, *args)`` for each file, in file order; in ``workers`` processes when more than one."""
    if int(workers) <= 1 or len(files) <= 1:
        return [function(path, *args) for path in files]
    with ProcessPoolExecutor(max_workers=min(int(workers), len(files))) as pool:
        return list(pool.map(function, files, *[[a] * len(files) for a in args]))


def _fits(pools: pd.DataFrame, test_tasks: set):
    """R's per-quantile fits: {learned key: {"pairs", "members", "served"}}."""
    fits = {}
    for tau, fp in pools.groupby("tau", sort=True):
        fp = fp.reset_index(drop=True)
        learned = set(zip(fp.geo_value, fp.lag))
        assigned = {}
        by_geo = {g: grp for g, grp in fp.groupby("geo_value", sort=False)}
        for g, lag in sorted(t for t in test_tasks if t not in learned):
            cand = by_geo.get(g)
            if cand is not None:       # same location, nearest lag, first row on ties
                pick = cand.pool.to_numpy()[int(np.argmin(np.abs(cand.lag.to_numpy() - lag)))]
            else:                      # a new location: the nearest lag overall
                pick = fp.pool.to_numpy()[int(np.argmin(np.abs(fp.lag.to_numpy() - lag)))]
            assigned[(g, lag)] = int(pick)
        for pid, grp in fp.groupby("pool", sort=False):
            members = sorted(zip(grp.geo_value, grp.lag))
            key = ",".join(f"{g}:{l}" for g, l in members)
            fit = fits.setdefault(key, {"pairs": [], "members": members, "served": set(members)})
            fit["pairs"].append((float(tau), int(pid)))
            fit["served"] |= {t for t, p in assigned.items() if p == int(pid)}
    return list(fits.values())


def plan(command, config, fold: int, pools_path: Path, batch_rows: int, workers: int = 1):
    """Batches of fits, each with the tasks it loads; the constant calendar indicators; expected tests."""
    files = triangle_files(Path(command[2]))
    origin = _Origin(Path(command[4]), fold)
    weekday_groups = json.loads(_flag(command, "--weekdays-json", "{}") or "{}")
    rows, train, test, tasks_at_lag, constant, scale_releases = _scan(
        files, origin, getattr(config, "genuine_training", True), getattr(config, "genuine_testing", True),
        weekday_groups, workers)
    pools = pd.read_csv(pools_path, dtype={"geo_value": str})
    pools = pools[pd.to_datetime(pools.cutoff) == origin.cutoff].copy()
    pools["lag"] = pools.lag.astype(int)
    test_tasks = {t for t, n in test.items() if n}
    fits = _fits(pools, test_tasks)
    train_at_lag = defaultdict(int)
    for (g, lag), n in train.items():
        train_at_lag[lag] += n
    complete, normal = [], []
    for fit in fits:
        fit["load"] = set(fit["members"]) | fit["served"]
        fit["fallback"] = sum(train.get(t, 0) for t in fit["members"]) < MIN_FIT_ROWS
        if fit["fallback"]:
            lags = {lag for _, lag in fit["served"]}
            for lag in lags:
                fit["load"] |= tasks_at_lag.get(lag, set())
            if sum(train_at_lag.get(lag, 0) for lag in lags) < MIN_FIT_ROWS:
                complete.append(fit); continue
        fit["rows"] = sum(rows.get(t, 0) for t in fit["load"])
        normal.append(fit)
    batches, current, size = [], [], 0
    for fit in sorted(normal, key=lambda f: -f["rows"]):
        if current and size + fit["rows"] > batch_rows:
            batches.append({"fits": current, "complete": False}); current, size = [], 0
        current.append(fit); size += fit["rows"]
    if current:
        batches.append({"fits": current, "complete": False})
    if complete:     # fits that may widen to all rows: one batch with every task
        batches.append({"fits": complete, "complete": True})
    for b in batches:
        b["load"] = set(rows) if b["complete"] else set().union(*(f["load"] for f in b["fits"]))
        b["rows"] = sum(rows.get(t, 0) for t in b["load"])
    return {"files": files, "batches": batches, "constant": constant, "test": test, "origin": origin,
            "scale_releases": scale_releases}


def _write_file(path: Path, wanted: list, root: Path) -> None:
    """One prepared file's rows for each batch that loads any of them, as verbatim lines."""
    d = pd.read_csv(path, usecols=lambda c: c in ("geo_value", "lag"), dtype={"geo_value": str})
    geo = d["geo_value"].astype(str).to_numpy() if "geo_value" in d else np.full(len(d), path.name.split(".")[0])
    if not any(w.keys() & set(pd.unique(geo)) for w in wanted):
        return
    code, tasks = pd.factorize(pd.MultiIndex.from_arrays([geo, d["lag"].astype(int).to_numpy()]), sort=False)
    lines = None
    for i, w in enumerate(wanted):
        take = np.fromiter((lag in w.get(g, ()) for g, lag in tasks), bool, len(tasks))
        if not take.any():
            continue
        if lines is None:
            lines = read_lines(path)
            body = np.asarray(lines[1:], dtype=object)
        text = "\n".join([lines[0]] + body[np.flatnonzero(take[code])].tolist()) + "\n"
        target = root / f"batch_{i:03d}" / "prepared" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".gz":
            with gzip.open(target, "wt", newline="", compresslevel=BATCH_INPUT_GZIP_LEVEL) as f:
                f.write(text)
        else:
            with open(target, "w", newline="") as f:
                f.write(text)


def _write_inputs(files, batches, root: Path, workers: int = 1):
    """Each batch's prepared folder: the rows of its tasks, verbatim lines of the prepared files."""
    wanted = [defaultdict(set) for _ in batches]          # batch -> location -> lags
    for i, b in enumerate(batches):
        for g, lag in b["load"]:
            wanted[i][g].add(lag)
    _map_files(_write_file, files, ([dict(w) for w in wanted], Path(root)), workers)


def _pairs_frame(fits):
    return pd.DataFrame([p for f in fits for p in f["pairs"]], columns=["tau", "pool"])


def fit_in_batches(command, config, schedule: pd.DataFrame, pools, output: Path, origin_dir, *,
                   batch_rows: int, workers: int = 1, log_dir: Path):
    """Run ``command`` (the one-process train_delphirf.R call for one origin) in batches; write its outputs
    (predictions, side files, provenance) where the one-process call would. Returns the batch statistics."""
    output = Path(output)
    fold = int(pd.Series(schedule["fold_id"]).iloc[0])
    work = output.parent / f"{output.name}.batches"
    work.mkdir(parents=True, exist_ok=True)
    began = perf_counter()
    p = plan(command, config, fold, Path(pools), int(batch_rows), PREP_WORKERS)
    batches = p["batches"]
    (work / "constant_calendar.txt").write_text("".join(f"{c}\n" for c in p["constant"]))
    # The adaptive scale of each location is measured from all its releases reported by the cutoff, but a
    # batch loads only some of its lags; every batch measures it from these releases instead, written as
    # the prepared files' own text (and compression) so R reads the same values.
    # A command that already names them (the chunked backtest's slice) keeps its own.
    scale_path = _flag(command, "--scale-releases")
    if scale_path is None:
        scale_path = work / ("scale_releases.csv.gz" if p["files"][0].name.endswith(".gz")
                             else "scale_releases.csv")
        p["scale_releases"].to_csv(scale_path, index=False)
    _write_inputs(p["files"], batches, work, PREP_WORKERS)
    jobs = []
    for i, b in enumerate(batches):
        bdir = work / f"batch_{i:03d}"
        (bdir / "prepared").mkdir(parents=True, exist_ok=True)
        _pairs_frame(b["fits"]).to_csv(bdir / "specs.csv", index=False)
        _pairs_frame([f for f in b["fits"] if f["fallback"]]).to_csv(bdir / "fallback_ok.csv", index=False)
        cmd = list(command)
        cmd[2] = str(bdir / "prepared"); cmd[5] = str(bdir / "predictions.csv.gz")
        if "--scale-releases" not in cmd:
            cmd += ["--scale-releases", str(scale_path)]
        cmd += ["--batch-specs", str(bdir / "specs.csv"), "--fallback-ok", str(bdir / "fallback_ok.csv"),
                "--constant-calendar", str(work / "constant_calendar.txt"), "--raw-parts", str(bdir / "raw_parts.rds"),
                "--batch-complete", "true" if b["complete"] else "false"]
        jobs.append((i, cmd, log_dir / f"{output.name}.batch_{i:03d}.log"))
    log_dir.mkdir(parents=True, exist_ok=True)
    running, pending = [], list(jobs)
    while pending or running:
        while pending and len(running) < max(1, int(workers)):
            i, cmd, log = pending.pop(0)
            handle = open(log, "w")
            running.append((i, subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT), handle, log))
        i, proc, handle, log = running.pop(0)
        rc = proc.wait(); handle.close()
        if rc:
            for _, other, h, _ in running:
                other.kill(); h.close()
            raise RuntimeError(f"DelphiRF batch {i} failed (Rscript exit {rc}); R output: {log}")
    parts = [str(work / f"batch_{i:03d}" / "raw_parts.rds") for i in range(len(batches))]
    taus = _flag(command, "--taus", "0.5")
    rscript = command[0]
    with open(log_dir / f"{output.name}.assemble.log", "w") as log:
        subprocess.run([rscript, str(resource_path("assemble_delphirf_parts.R")), str(output), "true", taus] + parts,
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    if origin_dir is not None:
        part = Path(origin_dir) / f"origin_{fold:03d}.csv.gz"
        if part.resolve() != output.resolve():
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(output.read_bytes())
    seconds = perf_counter() - began
    _merge_side_files(work, len(batches), output, p["origin"], seconds)
    _check_coverage(output, p["test"], Path(str(output) + ".dropped_test_rows.csv"),
                    Path(str(output) + ".fit_failures.csv"))
    # The batch inputs and raw parts are temporary (as large as several copies of the origin's rows); the
    # origin's outputs are complete. A failed origin keeps them for inspection.
    shutil.rmtree(work)
    return {"batches": len(batches), "fits": sum(len(b["fits"]) for b in batches),
            "widened_fits": sum(f["fallback"] for b in batches for f in b["fits"]),
            "complete_batch": any(b["complete"] for b in batches),
            "largest_batch_rows": max((b["rows"] for b in batches), default=0), "seconds": seconds}


def _concat_csv(paths, target: Path):
    frames = [pd.read_csv(q, dtype=str, keep_default_na=False, na_filter=False) for q in paths if q.is_file()]
    frames = [f for f in frames if len(f.columns)]
    if frames:
        columns = list(dict.fromkeys(c for f in frames for c in f.columns))
        pd.concat([f.reindex(columns=columns, fill_value="") for f in frames], ignore_index=True) \
            .to_csv(target, index=False)


def _merge_side_files(work: Path, n: int, output: Path, origin: _Origin, seconds: float):
    """The one-process call's side files, from the batches': failures, dropped test rows, fold seconds,
    provenance (counts summed)."""
    stems = [work / f"batch_{i:03d}" / "predictions.csv.gz" for i in range(n)]
    for name in ("fit_failures.csv", "dropped_test_rows.csv"):
        _concat_csv([Path(f"{s}.{name}") for s in stems], Path(f"{output}.{name}"))
    pd.DataFrame({"fold": [origin.fold], "cutoff": [origin.cutoff.date().isoformat()], "seconds": [seconds]}) \
        .to_csv(f"{output}.fold_seconds.csv", index=False)
    provs = [json.loads(Path(f"{s}.provenance.json").read_text()) for s in stems if Path(f"{s}.provenance.json").is_file()]
    if not provs:
        return
    merged = dict(provs[0])
    failures = [r for q in provs for r in (q.get("fit_failures") or [])]
    by_reason = defaultdict(int)
    for q in provs:
        for reason, count in (q.get("dropped_test_rows_by_reason") or {}).items():
            by_reason[reason] += int(count)
    prediction_failures = sum(int(q.get("fit_failure_count", 0)) for q in provs)
    merged.update(
        fit_failures=failures, fit_failure_count=prediction_failures,
        train_only_failure_count=sum(int(q.get("train_only_failure_count", 0)) for q in provs),
        fit_status="partial_failure" if prediction_failures else "complete",
        dropped_test_row_count=sum(int(q.get("dropped_test_row_count", 0)) for q in provs),
        dropped_test_rows_by_reason=dict(by_reason), fitting_seconds_total=seconds,
        fit_failures_file=f"{output}.fit_failures.csv", dropped_test_rows_file=f"{output}.dropped_test_rows.csv",
        fold_seconds_file=f"{output}.fold_seconds.csv",
        batched_fit={"batches": n, "batch_logs_in": str(output.parent / "logs")})
    Path(f"{output}.provenance.json").write_text(json.dumps(merged, indent=2, default=str))


def _check_coverage(output: Path, expected: dict, dropped_path: Path, failures_path: Path):
    """Every test row of the origin is forecast or recorded as dropped (or served by a failed fit); none twice."""
    pred = pd.read_csv(output, usecols=lambda c: c in ("method", "geo_value", "lag", "reference_date", "report_date"),
                       dtype={"geo_value": str})
    pred = pred[pred.method == REVROUTE] if "method" in pred else pred
    if pred.duplicated(["geo_value", "lag", "reference_date", "report_date"]).any():
        raise RuntimeError(f"batched fit: a test case was forecast twice in {output}")
    case = ["geo_value", "lag", "reference_date", "report_date"]
    cases = [pred[case]]
    if dropped_path.is_file() and dropped_path.stat().st_size:
        d = pd.read_csv(dropped_path, dtype={"geo_value": str})
        if len(d):       # a case is recorded once per quantile pool that could not forecast it
            cases.append(d[case])
    cases = pd.concat(cases, ignore_index=True).astype({"geo_value": str, "lag": int})
    cases = cases.astype({"reference_date": str, "report_date": str}).drop_duplicates()
    got = cases.groupby(["geo_value", "lag"]).size().to_dict()
    failed = pd.read_csv(failures_path) if failures_path.is_file() and failures_path.stat().st_size else pd.DataFrame()
    if len(failed) and (failed.get("kind") == "prediction").any():
        return          # a failed fit leaves its rows unforecast, as in the one-process fit
    missing = {k: n - got.get(k, 0) for k, n in expected.items() if n and got.get(k, 0) != n}
    if missing:
        sample = dict(list(missing.items())[:5])
        raise RuntimeError(f"batched fit: test rows not forecast as the one-process fit would ({len(missing)} "
                           f"tasks, e.g. {sample}); see {output}")


__all__ = ["eligible", "fit_in_batches", "plan"]
