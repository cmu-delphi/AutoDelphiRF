"""The chunked backtest: ``autodelphirf run``'s retrospective results without ever holding the whole
prepared triangle in memory. ``run`` takes it by default when county mode is on (``chunked_backtest``;
see ``chunked_backtest_choice``); when the run needs something it does not provide (``_unsupported``),
``run`` says why and loads the whole triangle.

At every US county (about 2,500 daily triangles, 250 million rows) the whole triangle is far larger than a
workstation's memory. This backtest computes the same results with the same functions, only changing how
the rows flow through memory:

1. **Checks and diagnosis** (once): ``run``'s preparation checks, target-lag resolution, and the input
   diagnosis, computed location chunk by location chunk (``diagnosis_parts``) and combined.
2. **Origins** (one at a time, in order, resumable): the rows origin *k* can use are cut verbatim from the
   prepared files into a slice; RevRoute pools are learned from the slice a location chunk at a time
   (keeping every earlier origin's pools, which carry the credibility history); DelphiRF fits the pools in
   row-limited batches (county mode). Each origin's predictions are kept as ``run`` keeps them
   (``_delphirf_predictions.csv.gz.by_origin/origin_NNN.csv.gz``) and split by location chunk.
3. **Assessment** (over the finished origins): for each location chunk, its whole prepared history and
   its DelphiRF predictions go through ``run``'s case construction, replay and standardization
   (``run.issue_forecasts``): every case and score depends only on its own location. The method
   comparison bootstrap and the web tables are assembled from the chunks in ``run``'s order, so they are
   identical to ``run``'s.

Results equal the whole-triangle ``run``: pools, standardized predictions and scores, bootstrap
comparisons, web tables, diagnostics (the raw per-origin DelphiRF files hold the same rows, possibly in
another order). Differences in form: the standardized predictions are written per location chunk
(``predictions_by_location/``) rather than as one ``predictions.csv.gz``; the forecast ledger, the
reassessment and the optional calibration/PIT tables are not produced.
"""
from __future__ import annotations

import gzip
import json
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..core.county_mode import active as county_mode_active
from ..core.log_scale import released_by
from ..core.io import describe_skipped_locations, read_csv, read_skipped_locations, triangle_files
from ..core.history import enforce_target_maturity, target_as_of_date, validate_target_dates
from ..core.config import write_resolved_config
from ..models.batched_fit import BATCH_INPUT_GZIP_LEVEL, read_lines
from ..models.delphirf_backend import train_delphirf, warn_incomplete
from ..models.registry import DELPHIRF_METHODS
from ..models.revroute_delphirf import PRIMARY_METHOD_ID, PRIMARY_METHODS, prepare_revroute_delphirf
from ..post_assessment.inference import pair_differences
from ..post_assessment.web_metrics import combine_web_metric_parts, web_metric_parts, write_web_tables
from ..pre_diagnosis.diagnosis import combine_diagnosis, diagnosis_parts
from . import run as R
from .methods import _pool_options, _stitch

#: Location files per pooling chunk (stage-1 task summaries), and per assessment chunk.
POOL_CHUNK_LOCATIONS = 100
ASSESS_CHUNK_LOCATIONS = 10
#: Rows of DelphiRF predictions read at a time when splitting an origin's predictions by location chunk.
PREDICTION_BLOCK_ROWS = 500_000
SIDE_FILES = ["preparation.json", "inventory.csv", "raw_source.txt", "raw_cleaning_audit.json",
              "skipped_locations.csv"]
SIDE_SUFFIXES = (".fold_seconds.csv", ".fit_failures.csv", ".dropped_test_rows.csv")


def _log(output: Path, line: str) -> None:
    print(line, flush=True)
    with open(output / "county_backtest.log", "a") as handle:
        handle.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    """Lag dtypes and dates, as ``run`` sets them on the loaded triangle."""
    frame = R.normalize_lag_dtypes(frame)
    for column in ("reference_date", "report_date", "target_date"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def _load(files: list[Path]) -> pd.DataFrame:
    """Whole locations, as ``run`` loads them (``load_prepared_triangles``) before the diagnosis."""
    return _typed(pd.concat([read_csv(path) for path in files], ignore_index=True))


class _Transform:
    """The row-wise steps ``run`` applies to the whole triangle before training (picklable)."""

    def __init__(self, as_of):
        self.as_of = as_of

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        return enforce_target_maturity(_typed(frame), self.as_of)


# --------------------------------------------------------------------------------------------------
# 1. diagnosis
# --------------------------------------------------------------------------------------------------

def _diagnose_chunk(files, schedule, target_lag):
    frame = _load(files)
    parts = diagnosis_parts(frame, schedule)
    validate_target_dates(frame, target_lag)
    geos = sorted(parts["locations"])
    return parts, geos


# --------------------------------------------------------------------------------------------------
# 2. origins
# --------------------------------------------------------------------------------------------------

def write_slice(files: list[Path], destination: Path, start: pd.Timestamp, end: pd.Timestamp) -> int:
    """The rows an origin can use -- released before the end of its test window, with a target after the
    start of its training window (training rows, test rows, and each location-lag's latest unresolved
    release, which anchors DelphiRF's weights) -- copied verbatim from each prepared file."""
    kept = 0
    for path in files:
        dates = pd.read_csv(path, usecols=["report_date", "target_date"], dtype=str, keep_default_na=False)
        lines = read_lines(path)
        if len(lines) - 1 != len(dates):
            raise ValueError(f"{path.name}: {len(lines) - 1} lines but {len(dates)} rows (a quoted "
                             "line break?); the chunked backtest copies rows as lines")
        keep = np.flatnonzero(((pd.to_datetime(dates.target_date) > start)
                               & (pd.to_datetime(dates.report_date) < end)).to_numpy())
        kept += len(keep)
        if len(keep):
            text = "\n".join([lines[0]] + [lines[i + 1] for i in keep]) + "\n"
            if path.suffix == ".gz":   # a temporary file: the text matters, not the compression
                with gzip.open(destination / path.name, "wt", newline="", compresslevel=BATCH_INPUT_GZIP_LEVEL) as handle:
                    handle.write(text)
            else:
                (destination / path.name).write_text(text, newline="")
    return kept


def scale_releases(files: list[Path], cutoff: pd.Timestamp) -> pd.DataFrame:
    """Every location's genuine releases reported by ``cutoff`` (``geo_value``, ``value_raw``), the
    releases its adaptive scale at that origin is measured from (``core.log_scale.released_by``). A
    slice drops the releases before its training window, so they are read here from the whole prepared
    files, ``value_raw`` as written, so every reader parses the same text."""
    frames = []
    for path in files:
        header = list(pd.read_csv(path, nrows=0).columns)
        columns = [c for c in ("geo_value", "report_date", "genuine_event", "value_raw") if c in header]
        frame = pd.read_csv(path, usecols=columns, dtype={"geo_value": str, "value_raw": str})
        if "geo_value" not in frame:
            frame["geo_value"] = path.name.split(".")[0]
        if "genuine_event" not in frame:
            frame["genuine_event"] = False
        frames.append(released_by(frame, cutoff))
    return pd.concat(frames, ignore_index=True)


def _split_predictions(part: Path, chunk_of_geo: dict, destination: Path) -> None:
    """One origin's DelphiRF predictions, as text, one file per assessment chunk."""
    destination.mkdir(parents=True, exist_ok=True)
    written = set()
    # In blocks of rows: an origin's predictions at every county are millions of rows.
    for frame in pd.read_csv(part, dtype=str, keep_default_na=False, na_filter=False,
                             chunksize=PREDICTION_BLOCK_ROWS):
        chunk = frame["geo_value"].map(chunk_of_geo)
        if chunk.isna().any():
            raise ValueError(f"{part}: predictions for locations outside the prepared triangle")
        for index, rows in frame.groupby(chunk.astype(int), sort=True):
            path = destination / f"chunk_{index:04d}.csv.gz"
            with gzip.open(path, "at" if index in written else "wt", newline="") as handle:
                rows.to_csv(handle, index=False, header=index not in written)
            written.add(index)


def _origin_pools(pool_path: Path, fold: int, destination: Path) -> None:
    """An already-learned origin's pools (when resuming between its pooling and its fits)."""
    pools = pd.read_csv(pool_path, dtype=str, keep_default_na=False, na_filter=False)
    pools[pools["fold"].astype(int).eq(fold)].to_csv(destination, index=False)


# --------------------------------------------------------------------------------------------------
# 3. assessment
# --------------------------------------------------------------------------------------------------

def _stitch_streaming(sources: list[Path], target: Path) -> None:
    """``methods._stitch`` (CSV files concatenated as text, in order) one file at a time when they share
    a header -- the same text -- else ``_stitch`` itself."""
    sources = [path for path in sources if path.is_file()]
    headers = [list(pd.read_csv(path, nrows=0).columns) for path in sources]
    if not sources or any(header != headers[0] for header in headers):
        _stitch(sources, target)
        return
    with gzip.open(target, "wt", newline="") as handle:
        for position, path in enumerate(sources):
            pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False).to_csv(
                handle, index=False, header=position == 0)


def _assess_chunk(index, files, schedule, config, params, as_of, comparator_parts, comparator_columns,
                  work, predictions_dir):
    prepared = enforce_target_maturity(_load(files), as_of)
    cases = R.build_cases(prepared, schedule, config.genuine_testing)
    result = {"cases": 0, "cutoffs": [], "timing": None, "web": None}
    if cases.empty:
        return result
    comparator = work / f"comparator_{index:04d}.csv.gz"
    _stitch_streaming(comparator_parts, comparator)
    if not comparator.is_file():   # no DelphiRF row for these locations: an empty file with the columns
        pd.DataFrame(columns=comparator_columns).to_csv(comparator, index=False)
    chunk_config = replace(config, comparator_file=comparator)
    wide, long, timing = R.issue_forecasts(cases, prepared, schedule, chunk_config, params)
    del prepared, cases
    comparator.unlink()
    long.to_csv(predictions_dir / f"chunk_{index:04d}.csv.gz", index=False, compression="gzip")
    scored = long[long.truth.notna()]
    assessment = R._genuine_event_rows(scored)
    # Bootstrap differences, by subset and comparison, split by origin: the whole-data table sorts by
    # (fold, geo_value, ...), so origin by origin, chunk by chunk, they are its rows in its order.
    point_pairs, distribution_pairs, subsets = R.bootstrap_comparisons(config)
    arrays = {}
    for subset, max_lag in subsets:
        data = assessment if max_lag is None else assessment[assessment.lag <= max_lag]
        for metric, pairs in (("absolute_error", point_pairs), ("wis_reporting", distribution_pairs)):
            for left, right in pairs:
                diff = pair_differences(data, metric, left, right)
                if diff is None:
                    continue
                for fold, rows in diff.groupby("fold", sort=True):
                    name = f"{subset}|{metric}|{left}|{right}|{int(fold)}"
                    arrays[name + "|reference_date"] = rows["reference_date"].to_numpy("datetime64[ns]")
                    arrays[name + "|difference"] = rows["difference"].to_numpy(float)
    np.savez(work / f"bootstrap_{index:04d}.npz", **arrays)
    result.update(cases=len(wide), cutoffs=sorted(pd.to_datetime(wide.cutoff).unique()),
                  timing=timing, web=web_metric_parts(scored))
    return result


def _bootstrap_differences(work: Path, chunks: int, folds: list[int]):
    stores = [np.load(work / f"bootstrap_{index:04d}.npz") for index in range(chunks)]

    def differences(subset, metric, left, right):
        refs, values = [], []
        for fold in folds:
            for store in stores:
                name = f"{subset}|{metric}|{left}|{right}|{fold}"
                if name + "|difference" in store.files:
                    refs.append(store[name + "|reference_date"])
                    values.append(store[name + "|difference"])
        if not values:
            return None
        return pd.DataFrame({"reference_date": np.concatenate(refs),
                             "difference": np.concatenate(values)})
    return differences


# --------------------------------------------------------------------------------------------------

def chunked_backtest_choice(config, *, diagnosis_only: bool = False, model_mode: str = "train",
                            incremental_update: bool = False, calibration: bool = False,
                            pit: bool = False) -> tuple[bool, list[str]]:
    """Whether ``run`` takes the chunked backtest: county mode on, ``chunked_backtest`` true, a retrospective
    training run. Also the reasons it cannot (county mode on, but the run needs the whole triangle)."""
    if not getattr(config, "chunked_backtest", True) or diagnosis_only or model_mode != "train" \
            or incremental_update:
        return False, []
    from ..core.county_mode import resolve_county_mode
    files = triangle_files(config.prepared_dir)
    schedule_path = Path(config.prepared_dir) / config.schedule_file
    if not files or not schedule_path.is_file():     # not a prepared dataset: `run`'s checks say why
        return False, []
    schedule = pd.read_csv(schedule_path)
    resolution = (str(schedule["temporal_resolution"].iloc[0])
                  if "temporal_resolution" in schedule and len(schedule) else "daily")
    if not resolve_county_mode(getattr(config, "county_mode", "auto"), len(files), resolution):
        return False, []
    reasons = _unsupported(config, files, schedule)
    if calibration or pit:
        reasons.append("calibration and PIT tables need every prediction at once")
    return not reasons, reasons


def _unsupported(config, files, schedule: pd.DataFrame) -> list[str]:
    """What the chunked backtest cannot do for this run (empty: it can run)."""
    reasons = []
    if not files or any(path.suffix == ".parquet" for path in files):
        reasons.append("the chunked backtest reads one CSV file per location")
    if "red" in config.prediction_layers:
        reasons.append("RED compares every location with every other")
    others = [method for method in config.prediction_layers
              if method in DELPHIRF_METHODS and method not in PRIMARY_METHODS]
    if others:
        reasons.append(f"the chunked backtest fits RevRoute DelphiRF only, not {others}")
    if "fold_id" in schedule:
        reasons.append("the schedule has fold_id (the chunked backtest numbers origins by date)")
    return reasons


#: State a chunked run leaves in its output folder and reuses when rerun with the same inputs.
RUN_KEY_FILE = "run_key.json"


def _run_key(config, files, schedule_path: Path) -> str:
    """The settings and input files (names, sizes, modification times) the reusable state depends on."""
    import hashlib
    from dataclasses import asdict
    from .. import __version__
    settings = {name: value for name, value in asdict(config).items() if name != "output_dir"}
    stats = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in files]
    payload = json.dumps({"settings": settings, "files": stats, "version": __version__,
                          "schedule": Path(schedule_path).read_text()}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _reset_if_stale(output: Path, work: Path, key: str) -> None:
    """Reuse the finished origins (a rerun resumes) only if they came from the same settings and inputs;
    otherwise remove this run's earlier state and start over."""
    key_file = work / RUN_KEY_FILE
    if key_file.is_file() and json.loads(key_file.read_text()).get("key") == key:
        return
    state = [output / "_delphirf_predictions.csv.gz.by_origin", output / "predictions_by_location",
             output / "stage2_states", output / "revroute_pools_by_quantile.csv",
             output / "revroute_pool_summary.csv", output / "revroute_pools.csv", work]
    if any(path.exists() for path in state[:-1]):
        print(f"Earlier results in {output} came from other settings or inputs (or a whole-triangle run); "
              "starting the backtest over.", flush=True)
    for path in state:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    work.mkdir(parents=True)
    key_file.write_text(json.dumps({"key": key}) + "\n")


def run_county_backtest(config, *, first_origin: int | None = None, last_origin: int | None = None,
                        assess: bool = True, post_assessment: bool = True, save_models: bool = True,
                        workers: int = 3, pool_chunk_locations: int = POOL_CHUNK_LOCATIONS,
                        assess_chunk_locations: int = ASSESS_CHUNK_LOCATIONS) -> dict:
    """Run origins ``first_origin``..``last_origin`` (1-based; default: every origin not yet finished),
    then (``assess``) the assessment of every finished origin (``post_assessment``: with the bootstrap
    comparison and the web tables). Origins must be run in order: each
    origin's pools use the credibility history of the earlier ones. A rerun resumes: finished origins
    are skipped, and an origin interrupted after its pooling continues with its fits."""
    started = perf_counter()
    stages = []
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    work = output / "county_work"
    work.mkdir(exist_ok=True)
    from .operational import (ensure_analysis_contract, read_autodelphirf_preparation,
                              recorded_archive_state, write_deployment_origin, write_model_manifest)

    # 1. checks, target lag, diagnosis -------------------------------------------------------------
    stage = perf_counter()
    files = triangle_files(config.prepared_dir)
    schedule = pd.read_csv(config.prepared_dir / config.schedule_file,
                           parse_dates=["test_date", "experiment_end_date"])
    reasons = _unsupported(config, files, schedule)
    if reasons:
        raise ValueError("the chunked backtest cannot run this dataset: " + "; ".join(reasons))
    preparation = read_autodelphirf_preparation(config.prepared_dir)
    R.check_cleaning_contract(config, preparation)
    skipped = read_skipped_locations(config.prepared_dir)
    if not skipped.empty:
        print(f"{len(skipped)} location(s) were skipped during preparation and are not forecast or "
              "evaluated:", flush=True)
        print("\n".join(describe_skipped_locations(skipped)), flush=True)
    ensure_analysis_contract(config.prepared_dir, output)
    header = read_csv(files[0], nrows=0)
    R.check_scaled(header, config)
    _reset_if_stale(output, work, _run_key(config, files, config.prepared_dir / config.schedule_file))
    schedule = schedule.sort_values("test_date", kind="stable").reset_index(drop=True)
    total = len(schedule)
    modeling_profile = R.modeling_profile_of(config, preparation)
    target_lag = R.resolve_run_target_lag(config, schedule, preparation, output)
    as_of = target_as_of_date(schedule)
    assess_groups = [files[i:i + assess_chunk_locations] for i in range(0, len(files), assess_chunk_locations)]
    diagnosis_file = work / "diagnosis.pkl"
    if diagnosis_file.is_file():
        diagnosed = pickle.loads(diagnosis_file.read_bytes())
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            diagnosed = list(pool.map(_diagnose_chunk, assess_groups, [schedule] * len(assess_groups),
                                      [target_lag] * len(assess_groups)))
        diagnosis_file.write_bytes(pickle.dumps(diagnosed))
    geos = [group_geos for _, group_geos in diagnosed]
    for before, after in zip(geos, geos[1:]):
        if before and after and before[-1] >= after[0]:
            raise ValueError("location files are not in location order; the chunked backtest assembles "
                             "the assessment chunk by chunk in location order")
    summary, missingness = combine_diagnosis([parts for parts, _ in diagnosed], schedule, modeling_profile)
    (output / "diagnostics").mkdir(exist_ok=True)
    (output / "diagnostics" / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    missingness.to_csv(output / "diagnostics" / "missingness.csv", index=False)
    chunk_of_geo = {geo: index for index, group_geos in enumerate(geos) for geo in group_geos}
    resolution = (str(schedule["temporal_resolution"].iloc[0])
                  if "temporal_resolution" in schedule and len(schedule) else "daily")
    county_record = {"setting": getattr(config, "county_mode", "auto"), "active": True,
                     "locations": summary["locations"], "temporal_resolution": resolution,
                     "chunked_backtest": True}
    stages.append({"stage": "checks_and_diagnosis", "seconds": perf_counter() - stage})
    _log(output, f"County mode on, chunked backtest: {summary['locations']:,} locations, {summary['rows']:,} "
                 f"prepared rows, {total} origins, target lag {target_lag}. Origins one at a time from slices "
                 "of the prepared files (a rerun resumes); the assessment location chunk by location chunk. "
                 "The results are the same as loading the whole triangle.")

    # 2. origins ---------------------------------------------------------------------------------
    stage = perf_counter()
    labels = {method: DELPHIRF_METHODS[method] for method in config.prediction_layers
              if method in DELPHIRF_METHODS}
    trained = output / "_delphirf_predictions.csv.gz"
    origin_dir = Path(str(trained) + ".by_origin")
    origin_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output / "models" if save_models else None
    pool_path = output / "revroute_pools_by_quantile.csv"
    summary_path = output / "revroute_pool_summary.csv"

    def done(k):
        return (origin_dir / f"origin_{k + 1:03d}.done.json").is_file()

    if labels:
        first = first_origin or next((k + 1 for k in range(total) if not done(k)), total + 1)
        last = last_origin or total
        if not 1 <= first <= total + 1 or last > total:
            raise ValueError(f"origins must lie in 1..{total}")
        for k in range(first - 1, last):
            if done(k):
                continue
            earlier = [j + 1 for j in range(k) if not done(j)]
            if earlier:
                raise ValueError(f"origin {k + 1} needs origins {earlier} first: each origin's pools "
                                 "use the credibility history of the earlier origins")
            began = perf_counter()
            row = schedule.iloc[k]
            cutoff = pd.Timestamp(row.test_date)
            start = cutoff - pd.Timedelta(days=int(row.training_days))
            end = cutoff + pd.Timedelta(days=int(row.testing_days))
            slice_dir = work / "slices" / f"origin_{k + 1:03d}"
            if slice_dir.exists():
                shutil.rmtree(slice_dir)
            slice_dir.mkdir(parents=True)
            for name in SIDE_FILES + [config.schedule_file]:
                if (config.prepared_dir / name).exists():
                    shutil.copy2(config.prepared_dir / name, slice_dir / name)
            groups = [files[i:i + 25] for i in range(0, len(files), 25)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                kept = sum(pool.map(write_slice, groups, [slice_dir] * len(groups),
                                    [start] * len(groups), [end] * len(groups)))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                releases = pd.concat(list(pool.map(scale_releases, groups, [cutoff] * len(groups))),
                                     ignore_index=True)
            # In the triangles' own format, so R reads it with the same parser.
            releases_path = slice_dir.with_name(
                f"origin_{k + 1:03d}.scale_releases.csv" + (".gz" if files[0].name.endswith(".gz") else ""))
            releases.to_csv(releases_path, index=False)
            sliced = perf_counter() - began
            from ..revroute.pooling.compact.chunks import PreparedChunks
            prepared = PreparedChunks(slice_dir, files_per_chunk=pool_chunk_locations,
                                      transform=_Transform(as_of),
                                      scale_releases=(cutoff, releases_path))
            config_k = replace(config, prepared_dir=slice_dir)
            current_pools = origin_dir / f"origin_{k + 1:03d}.pools.csv"
            state_dir = output / "stage2_states"
            with county_mode_active(state_dir):
                pooled_already = summary_path.is_file() and cutoff in set(
                    pd.to_datetime(pd.read_csv(summary_path, usecols=["cutoff"]).cutoff))
                if pooled_already:
                    _origin_pools(pool_path, k + 1, current_pools)
                else:
                    current_pools.unlink(missing_ok=True)
                    prepare_revroute_delphirf(prepared, schedule.iloc[:k + 1], trained,
                                              preserve_existing=k > 0, progress_total=total,
                                              current_output=current_pools, **_pool_options(config))
                pooled = perf_counter() - began - sliced
                part = origin_dir / f"origin_{k + 1:03d}.csv.gz"
                _, fit_seconds, provenance = train_delphirf(
                    config_k, None, schedule.iloc[[k]].assign(fold_id=k + 1), labels, part,
                    pools=current_pools, model_dir=model_dir, latest_fold=total, origin_dir=origin_dir,
                    save_models=save_models, scale_releases=releases_path)
            if state_dir.is_dir() and not any(state_dir.iterdir()):
                state_dir.rmdir()
            _split_predictions(part, chunk_of_geo, work / "predictions" / f"origin_{k + 1:03d}")
            current_pools.unlink(missing_ok=True)
            shutil.rmtree(slice_dir)
            releases_path.unlink(missing_ok=True)
            seconds = {"slice": sliced, "pools": pooled, "delphirf": fit_seconds,
                       "total": perf_counter() - began}
            (origin_dir / f"origin_{k + 1:03d}.done.json").write_text(json.dumps(
                {"origin": k + 1, "cutoff": str(cutoff.date()), "slice_rows": kept, "seconds": seconds,
                 "provenance": provenance}, indent=2, default=str))
            _log(output, f"Origin {k + 1} of {total} ({cutoff.date()}): {kept:,} rows; slice "
                         f"{sliced / 60:.1f} min, pools {pooled / 60:.1f} min, DelphiRF "
                         f"{fit_seconds / 60:.1f} min")
    finished = [k for k in range(total) if done(k)]
    stages.append({"stage": "origins", "seconds": perf_counter() - stage})
    records = [json.loads((origin_dir / f"origin_{k + 1:03d}.done.json").read_text()) for k in finished]
    delphirf_seconds = sum(record["seconds"]["delphirf"] for record in records)
    provenance = None
    if labels and records:
        parts = [origin_dir / f"origin_{k + 1:03d}.csv.gz" for k in finished]
        for suffix in SIDE_SUFFIXES:
            _stitch([Path(str(part) + suffix) for part in parts], Path(str(trained) + suffix))
        provenances = [record["provenance"] for record in records]
        provenance = dict(provenances[-1])
        by_reason = {}
        for p in provenances:
            for reason, count in (p.get("dropped_test_rows_by_reason") or {}).items():
                by_reason[reason] = by_reason.get(reason, 0) + int(count)
        failures = sum(int(p.get("fit_failure_count", 0)) for p in provenances)
        provenance.update(
            fit_failure_count=failures,
            train_only_failure_count=sum(int(p.get("train_only_failure_count", 0)) for p in provenances),
            fit_failures=[row for p in provenances for row in (p.get("fit_failures") or [])],
            fit_status="partial_failure" if failures else "complete",
            dropped_test_row_count=sum(int(p.get("dropped_test_row_count", 0)) for p in provenances),
            dropped_test_rows_by_reason=by_reason,
            fitting_seconds_total=sum(float(p.get("fitting_seconds_total", 0)) for p in provenances),
            fit_failures_file=str(trained) + ".fit_failures.csv",
            dropped_test_rows_file=str(trained) + ".dropped_test_rows.csv",
            fold_seconds_file=str(trained) + ".fold_seconds.csv",
            backtest_by_origin=True, by_origin_dir=str(origin_dir), chunked_backtest=True,
            origins=[k + 1 for k in finished])
        Path(str(trained) + ".provenance.json").write_text(json.dumps(provenance, indent=2, default=str))
        warn_incomplete(provenance, trained)
        provenance["primary_method_id"] = PRIMARY_METHOD_ID
        if save_models:
            write_model_manifest(model_dir, output, provenance)
            write_deployment_origin(output, pd.Timestamp(schedule.test_date.iloc[finished[-1]]))
        config = replace(config, comparator_file=origin_dir,
                         comparator_methods={**config.comparator_methods, **labels},
                         comparator_quantile_template="q{tau:g}")
    write_resolved_config(config, output / "resolved_config.json")
    manifest = {"dataset": config.name, "chunked_backtest": True, "origins_finished": [k + 1 for k in finished],
                "origins": len(finished), "methods": list(config.prediction_layers),
                "evaluation_scale": "reporting",
                "delphirf_provenance": provenance, "models_saved": save_models,
                "county_mode": county_record, "delphirf_seconds": delphirf_seconds,
                "origin_seconds": {record["origin"]: record["seconds"] for record in records},
                "skipped_locations": skipped.to_dict("records")}
    if not (assess and finished):
        manifest.update(post_assessment=False, wall_seconds=perf_counter() - started)
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        pd.DataFrame(stages).to_csv(output / "runtime_pipeline_stages.csv", index=False)
        return manifest

    # 3. assessment ------------------------------------------------------------------------------
    stage = perf_counter()
    assessed = schedule.iloc[finished].assign(fold_id=[k + 1 for k in finished])
    params = R.forecast_params(config, assessed, target_lag)
    predictions_dir = output / "predictions_by_location"
    if predictions_dir.exists():
        shutil.rmtree(predictions_dir)
    predictions_dir.mkdir()
    assess_work = work / "assessment"
    if assess_work.exists():
        shutil.rmtree(assess_work)
    assess_work.mkdir()
    comparator_parts = [[work / "predictions" / f"origin_{k + 1:03d}" / f"chunk_{index:04d}.csv.gz"
                         for k in finished] for index in range(len(assess_groups))]
    n = len(assess_groups)
    comparator_columns = list(pd.read_csv(origin_dir / f"origin_{finished[0] + 1:03d}.csv.gz", nrows=0).columns)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_assess_chunk, range(n), assess_groups, [assessed] * n, [config] * n,
                                [params] * n, [as_of] * n, comparator_parts, [comparator_columns] * n,
                                [assess_work] * n, [predictions_dir] * n))
    cases = sum(result["cases"] for result in results)
    if not cases:
        raise ValueError("the configured test windows produced no forecast cases")
    timings = [result["timing"] for result in results if result["timing"] is not None]
    timing = (pd.concat(timings).groupby(["fold", "cutoff", "training_days"], as_index=False).sum()
              if timings else pd.DataFrame())
    if post_assessment:     # as `run`: the method comparison and the web tables are the post-assessment
        differences = _bootstrap_differences(assess_work, n, [k + 1 for k in finished])
        R.method_comparison_bootstrap(None, config, differences=differences).to_csv(
            output / "bootstrap_pairwise_comparisons.csv", index=False)
        write_web_tables(combine_web_metric_parts([result["web"] for result in results
                                                   if result["web"] is not None]), output)
    R.write_runtime_tables(output, timing, params, config, tuple(labels), delphirf_seconds)
    raw_update = recorded_archive_state(config.prepared_dir, output)
    shutil.rmtree(assess_work)
    stages.append({"stage": "assessment", "seconds": perf_counter() - stage})
    origins = len({cutoff for result in results for cutoff in result["cutoffs"]})
    manifest.update(cases=cases, origins=origins, method_params=params, post_assessment=post_assessment,
                    predictions_dir=str(predictions_dir), raw_archive_update=raw_update,
                    not_produced=["predictions.csv.gz (see predictions_dir)", "forecast_ledger.csv.gz",
                                  "reassessment", "calibration", "pit"],
                    wall_seconds=perf_counter() - started)
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    pd.DataFrame(stages).to_csv(output / "runtime_pipeline_stages.csv", index=False)
    _log(output, f"Assessment: {cases:,} cases over {origins} origins, {n} location chunks "
                 f"({(perf_counter() - stage) / 60:.1f} min)")
    return manifest


__all__ = ["run_county_backtest", "write_slice"]
