"""Retrospective backtest cases: schedules, cutoffs, test windows and genuine-event selection.

Also the input checks that directly govern which cases exist: the lag dtypes the case joins need,
the raw-cleaning contract, the modeling profile fixed at preparation, and the run's target lag.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from ..core.config import DatasetConfig
from ..core.context import full_context_columns
from ..core.defaults import parse_genuine_event, provisional_column
from ..core.log_scale import is_scaled, rescale_at_cutoff
from ..pre_diagnosis.diagnosis import resolve_target_lag

KEYS = ["fold", "cutoff", "geo_value", "reference_date", "report_date", "target_date", "lag"]

#: Columns that must be integer-typed for the joins downstream to work.
#: ``merge_asof`` refuses to match an int64 key against a float64 one, and a
#: lag is conceptually a whole number of days either way.
INTEGER_COLUMNS = ("lag", "target_lag")


def build_cases(prepared: pd.DataFrame, schedule: pd.DataFrame,
                genuine_only: bool = True) -> pd.DataFrame:
    """Build forecast cases from states visible in each test window.

    Only releases before the target lag (l < L) need a forecast. A case whose
    reference date has not reached t + L carries a missing truth (see
    ``enforce_target_maturity``): it is forecast, and scored only once a later
    archive supplies its target.

    On a log1p(x / a) triangle (one with a ``log1p_scale`` column), each case's
    working-scale columns -- ``truth``, ``Null`` and the issued context -- are
    on its location's scale at the case's cutoff, recorded in ``log1p_scale``
    (see ``core.log_scale``), as are the DelphiRF fits of that cutoff.
    """
    if "genuine_event" not in prepared:
        raise ValueError("prepared forecast data requires a genuine_event column")
    target = str(schedule.target_column.iloc[0])
    scaled = is_scaled(prepared)
    columns = KEYS + ["truth", "Null", "genuine_event"]
    if scaled:
        context, _ = full_context_columns(prepared)
        columns += ["log1p_scale"] + [c for c in context if c not in columns]
        columns += [c for c in ("upper_bound",) if c in prepared]
    rows = []
    ordered = schedule.sort_values("test_date").reset_index(drop=True)
    for index, item in ordered.iterrows():
        cutoff = pd.Timestamp(item.test_date)
        if "testing_days" in ordered and pd.notna(item.get("testing_days")):
            end = cutoff + pd.Timedelta(days=int(item.testing_days))
        else:
            end = (pd.Timestamp(ordered.test_date.iloc[index + 1])
                   if index + 1 < len(ordered) else pd.Timestamp(item.experiment_end_date))
        visible = prepared[prepared.report_date.ge(cutoff) & prepared.report_date.lt(end)].copy()
        visible = rescale_at_cutoff(visible, prepared, cutoff)
        if genuine_only:
            visible = visible[parse_genuine_event(visible.genuine_event,
                                                  source="prepared genuine_event")]
        provisional = provisional_column(target)
        visible = visible[visible.log_value_7dav.notna() & visible[provisional].notna()].copy()
        if pd.notna(item.get("target_lag")):
            visible = visible[visible.lag < int(item.target_lag)].copy()
        visible["fold"] = int(item.get("fold_id", index + 1))
        visible["cutoff"] = cutoff
        visible["truth"] = pd.to_numeric(visible[target], errors="coerce")
        # Null carries forward the provisional value Y_itl on the target's scale.
        visible["Null"] = visible[provisional].astype(float)
        # Whether a release was actually reported at this lag (False for a value
        # carried forward by the grid), so evaluation can always be split by it.
        visible["genuine_event"] = parse_genuine_event(
            visible.genuine_event, source="prepared genuine_event")
        rows.append(visible[columns])
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.concat(rows, ignore_index=True)


def genuine_event_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return genuine forecast events and require explicit event provenance."""
    if "genuine_event" not in frame:
        raise ValueError("genuine-event assessment requires a genuine_event column")
    return frame[parse_genuine_event(frame.genuine_event,
                                    source="forecast genuine_event")].copy()


def normalize_lag_dtypes(prepared: pd.DataFrame) -> pd.DataFrame:
    """Coerce the lag columns to a nullable integer dtype.

    DelphiRF's ``data_preprocessing`` writes ``lag``/``target_lag`` as doubles
    (date arithmetic in R yields a numeric difftime), and a hand-built CSV
    triangle picks up float64 the moment one value is missing. Either one
    reaches joins and lag arithmetic that compare dtypes exactly and raise
    rather than coerce.
    Normalizing once here means no downstream module has to care which
    producer wrote the triangle.

    A non-integral value is an error, not something to round away: a lag of
    3.5 days means the triangle was built against a different notion of a
    reporting day, and silently truncating it would misalign every target date.

    A column with no missing values becomes plain ``int64`` rather than the
    nullable ``Int64``, because ``merge_asof`` compares join-key dtypes
    exactly and an extension dtype on one side is as much a mismatch as a
    float. Only ``target_lag``, which is legitimately missing for an episode
    without an available target value needs the nullable dtype.
    """
    for column in INTEGER_COLUMNS:
        if column not in prepared or pd.api.types.is_integer_dtype(prepared[column]):
            continue
        values = pd.to_numeric(prepared[column], errors="coerce")
        observed = values.dropna()
        fractional = observed[observed != observed.round()]
        if not fractional.empty:
            raise ValueError(
                f"prepared-triangle column {column!r} holds non-integral values "
                f"(e.g. {fractional.iloc[0]}); a lag must be a whole number of days.")
        dtype = "Int64" if values.isna().any() else "int64"
        prepared = prepared.assign(**{column: values.astype(dtype)})
    return prepared


def cases_by_origin(cases: pd.DataFrame, training_days: int | dict, *,
                    should_stop=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cases of every origin in calendar order, with a per-origin timing table."""
    issued, timings = [], []
    folds = cases[["fold", "cutoff"]].drop_duplicates().sort_values("cutoff")
    for position, item in enumerate(folds.itertuples(index=False), start=1):
        if should_stop:
            should_stop()
        began = perf_counter()
        fold, cutoff = item.fold, pd.Timestamp(item.cutoff)
        issued.append(cases[cases.fold.eq(fold)].copy().reset_index(drop=True))
        days = int(training_days[fold]) if isinstance(training_days, dict) else int(training_days)
        timings.append({"fold": fold, "cutoff": cutoff, "training_days": days,
                        "fold_total_seconds": perf_counter() - began})
        print(f"Evaluated retraining date {position} of {len(folds)}", flush=True)
    return (pd.concat(issued, ignore_index=True) if issued else cases.iloc[:0].copy(),
            pd.DataFrame(timings))


def training_windows(schedule: pd.DataFrame) -> dict:
    """Fold -> training days. Training windows are schedule data, not a dataset-wide constant, so
    retrospective studies may vary them across origins without splitting the dataset into runs."""
    fold_ids = (schedule["fold_id"].astype(int) if "fold_id" in schedule
                else pd.Series(schedule.index + 1, index=schedule.index))
    return dict(zip(fold_ids, schedule.training_days.astype(int)))


def forecast_params(config: DatasetConfig, schedule: pd.DataFrame, target_lag: int) -> dict:
    """The method parameters of a run (case issuing and the runtime tables)."""
    params = dict(config.method_params)
    if config.initial_lag is not None:
        params["initial_lag"] = config.initial_lag
    params["target_column"] = str(schedule.target_column.iloc[0])
    params["target_lag"] = target_lag
    return params


def check_cleaning_contract(config: DatasetConfig, preparation: dict) -> None:
    # The diagnosis (Python) and preparation (R) clean the raw archive with one
    # contract; their retained rows legitimately differ by scope (lag bound,
    # as-of date), which each audit states. Only a contract mismatch is an error.
    diagnosis_audit = (preparation.get("diagnosis") or {}).get("raw_cleaning_audit") or {}
    preparation_audit_path = config.prepared_dir / "raw_cleaning_audit.json"
    if diagnosis_audit and preparation_audit_path.is_file():
        preparation_audit = json.loads(preparation_audit_path.read_text())
        if diagnosis_audit.get("contract_version") != preparation_audit.get("contract_version"):
            raise ValueError(
                f"dataset '{config.name}': the diagnosis used raw-cleaning contract "
                f"{diagnosis_audit.get('contract_version')} but preparation used "
                f"{preparation_audit.get('contract_version')}; re-run `autodelphirf prepare`.")


def modeling_profile_of(config: DatasetConfig, preparation: dict) -> dict:
    """The weekday groups and lag terms fixed at preparation (what training uses)."""
    resolved_preprocessing = preparation["resolved_preprocessing"]
    modeling_profile = {
        "weekday_groups": resolved_preprocessing.get("weekday_groups") or {},
        "weekday_groups_source": resolved_preprocessing.get("weekday_groups_source"),
        "lag_terms": list(resolved_preprocessing.get("lag_terms") or []),
    }
    # The weekday groups and lag terms are fixed at preparation and recorded in
    # preparation.json, which training reads. A revision_profile left in a
    # dataset JSON by an older version is not a second setting: it must agree.
    stale = config.revision_profile or {}
    conflicts = [key for key in ("weekday_groups", "lag_terms")
                 if key in stale and stale[key] != modeling_profile[key]]
    if conflicts:
        raise ValueError(
            f"dataset '{config.name}': revision_profile in the dataset JSON sets {conflicts} "
            "differently from the prepared dataset, which is what training uses. Weekday groups "
            "and lag terms are chosen at preparation: set preprocessing.weekday_groups (ISO "
            "weekday numbers) in the raw configuration and re-run `autodelphirf prepare`, then "
            "remove revision_profile from the dataset JSON.")
    return modeling_profile


def resolve_run_target_lag(config: DatasetConfig, schedule: pd.DataFrame, preparation: dict,
                           output: Path) -> int:
    """The run's target lag (the schedule's, chosen at preparation); recorded in
    ``target_lag_resolution.json``."""
    # The target lag is settled before any case is built or model trained.
    # Target lag L is the user's choice, made at `autodelphirf prepare` and
    # recorded in the prepared schedule: the triangle's target column and
    # target_date encode it. Its evidence comes only from the raw archive and
    # is recorded in preparation.json; a prepared triangle is never diagnosed.
    built = (set(schedule.target_lag.dropna().astype(int)) if "target_lag" in schedule
             else set())
    if len(built) > 1:
        raise ValueError(f"dataset '{config.name}': the schedule mixes target lags "
                         f"{sorted(built)}; a run uses one target lag")
    user_lag = built.pop() if built else None
    recorded = preparation.get("diagnosis") or {}
    recorded_range = recorded.get("target_lag_suggested_range")
    diagnosed = {
        "selected_target_lag": None,
        "suggested_target_lag_range": recorded_range,
        "status": ("skipped: the target lag was specified"
                   if user_lag is not None and (recorded_range is None or recorded_range.get("skipped"))
                   else "raw archive diagnosis recorded during preprocessing"
                   if recorded_range is not None else "not diagnosed"),
        "completion": recorded.get("target_lag_completion_curve", {}),
        "source": "preparation.json (raw archive)",
    }
    resolved, reason = resolve_target_lag(diagnosed, user_lag, user_lag is not None, config.name)
    print(f"Target lag: {resolved} days ({reason}); diagnostic range: "
          f"{diagnosed.get('suggested_target_lag_range')}", flush=True)
    target_lag_record = {"resolved": resolved, "reason": reason,
                         "user_target_lag": user_lag, "user_confirmed": user_lag is not None,
                         "diagnosed": diagnosed}
    (output / "target_lag_resolution.json").write_text(
        json.dumps(target_lag_record, indent=2, default=str) + "\n")
    return resolved
