"""Re-assessment of issued forecasts against newer forecasts of the same target.

On every release ``r``, each forecast of a target issued at ``s`` with age
``a = r - s`` in ``1..horizon`` days is re-assessed against the forecast of the
same target issued on ``r``:

* flag  ``W_{s,r} = 1`` if the newest median lies outside the earlier forecast's
  central 80% interval (``median_r < lower_s`` or ``median_r > upper_s``), on the
  reporting scale (``flag_lower``/``flag_median``/``flag_upper``);
* direction ``+1`` when the newest median lies above the earlier interval
  (the earlier forecast looks too low), ``-1`` when below, ``0`` when not flagged;
* scores ``p_below = P_r(Y < lower_s)`` and ``p_above = P_r(Y > upper_s)``: the
  newest forecast's probability that the target falls below or above the earlier
  80% interval, from its working-scale quantiles (quantile function linear between
  levels, mass beyond the outermost quantiles held at the outermost levels; strict
  tails, so repeated quantiles at a bound are a point mass counted as inside). ``p_out = p_below + p_above``
  ranks decisions for PR-AUC. The flag is exactly ``max(p_below, p_above) > 0.5``
  up to ties at the interval bounds;
* ``J_{s,r} = |median_r - median_s| / (upper_s - lower_s)`` on the working scale,
  NaN when the earlier interval has zero width, kept for reference.

Each ``(s, r)`` pair is one decision, graded by the earlier forecast's interval
miss (the target value outside its 80% interval). The forecast issued on ``r``
is not assessed on ``r``; it is the reference for earlier forecasts and is
re-assessed on later releases. Flags use only forecasts issued on or before
``r``; target values enter only through the ``miss`` column used to evaluate
them.

Typical use::

    decisions = reassess(forecasts)                 # one row per (s, r) decision
    by_age = evaluate_by_age(decisions)             # metrics by days since issue

Interval decisions are invariant to a strictly increasing transform in exact
arithmetic, but ties (a median equal to an interval bound) are exact only on the
reporting scale, so flags use the reporting-scale quantiles. The scores are
computed on the working scale used for model fitting.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..core.defaults import parse_genuine_event

__all__ = ["reassess", "age_counts", "evaluate_by_age", "average_precision",
           "run_reassessment", "write_reassessment"]


LEVELS = (.01, .025, .1, .25, .5, .75, .9, .975, .99)


def _cdf(x: np.ndarray, quantiles: np.ndarray, taus: np.ndarray, *, strict: bool) -> np.ndarray:
    """Row-wise predictive probability at ``x`` from sorted quantiles (rows) at sorted
    levels ``taus``, with the quantile function linear between adjacent levels.

    ``strict=True`` gives ``P(Y < x)``: the largest level whose quantile lies below ``x``
    (the left limit); ``strict=False`` gives ``P(Y <= x)``: the largest level whose
    quantile lies at or below ``x`` (the right limit). The two differ only where
    quantiles are repeated at ``x`` (a point mass). Mass beyond the outermost quantiles
    is held at the outermost levels: ``P(Y < x) = taus[0]`` at or below the lowest
    quantile and ``P(Y <= x) = taus[-1]`` at or above the highest. A forecast whose
    quantiles all equal ``x`` thus has ``P(Y < x) = taus[0]`` and
    ``P(Y > x) = 1 - taus[-1]``.
    """
    F = np.full(len(x), taus[0], float)
    for j in range(len(taus) - 1):
        a, b = quantiles[:, j], quantiles[:, j + 1]
        if strict:
            full, part = b < x, (a < x) & (x <= b) & (b > a)
        else:
            full, part = b <= x, (a <= x) & (x < b)
        frac = (x - a) / np.where(b > a, b - a, 1.0)
        cand = np.where(full, taus[j + 1],
                        np.where(part, taus[j] + frac * (taus[j + 1] - taus[j]), -np.inf))
        F = np.maximum(F, cand)
    return F


def reassess(
    forecasts: pd.DataFrame,
    *,
    horizon: int = 14,
    keys: Sequence[str] = ("geo_value", "reference_date"),
    issue_col: str = "report_date",
    lower: str = "q0.1_working",
    median: str = "q0.5_working",
    upper: str = "q0.9_working",
    miss: str = "miss",
    target_col: str | None = "target_date",
    flag_lower: str | None = None,
    flag_median: str | None = None,
    flag_upper: str | None = None,
    score_quantiles: Sequence[tuple[float, str]] | None = None,
    miss_direction: str | None = "miss_direction",
) -> pd.DataFrame:
    """Return one row per re-assessment decision.

    Parameters
    ----------
    forecasts
        One row per issued forecast: target ``keys``, issue date ``issue_col``,
        the earlier forecast's ``lower``/``median``/``upper`` quantiles and its
        interval-miss indicator ``miss`` (1/0, NaN if unknown). Each target must
        have at most one forecast per issue date.
    horizon
        Largest age (days since issue) at which a forecast is re-assessed.
    target_col
        Date at which the target value becomes available; if given, the output
        includes ``lead_days = target_date - release_date``.
    flag_lower, flag_median, flag_upper
        Quantile columns for the flag; each defaults to the corresponding score
        column (``lower``/``median``/``upper``).
    score_quantiles
        ``(level, column)`` pairs of the working-scale quantiles from which the
        newest forecast's CDF is interpolated for ``p_below``/``p_above``, in any
        order (they are sorted by level; levels must be distinct and in (0, 1)). By
        default the nine levels ``q{tau}_working`` when all are present, otherwise
        ``lower``/``median``/``upper`` at 0.1/0.5/0.9.
    miss_direction
        Optional column with the direction of the earlier forecast's miss (-1 below,
        +1 above, 0 inside, NaN unknown); when present the output carries
        ``miss_below`` and ``miss_above``.

    Returns
    -------
    DataFrame with columns ``release_date``, ``issue_date``, ``age`` (days),
    ``miss``, ``flag`` (0/1), ``direction`` (-1/0/+1), ``p_below``, ``p_above``,
    ``p_out``, ``jump`` (J, NaN for zero-width intervals), ``miss_below`` and
    ``miss_above`` when ``miss_direction`` is present and, when ``target_col`` is
    given, ``lead_days``.
    """
    keys = list(keys)
    if score_quantiles is None:
        nine = [(tau, f"q{tau:g}_working") for tau in LEVELS]
        score_quantiles = (nine if all(c in forecasts for _, c in nine)
                           else [(.1, lower), (.5, median), (.9, upper)])
    score_quantiles = sorted(((float(t), c) for t, c in score_quantiles), key=lambda p: p[0])
    taus = np.array([t for t, _ in score_quantiles], float)
    qcols = [c for _, c in score_quantiles]
    if len(taus) < 2 or not np.all((taus > 0) & (taus < 1)) or np.any(np.diff(taus) <= 0):
        raise ValueError("score_quantiles need at least two distinct levels strictly between 0 and 1")
    if len(set(qcols)) != len(qcols):
        raise ValueError("score_quantiles must name a different column for each level")
    has_dir = bool(miss_direction) and miss_direction in forecasts
    flag_lower = flag_lower or lower
    flag_median = flag_median or median
    flag_upper = flag_upper or upper
    cols = list(dict.fromkeys(keys + [issue_col, lower, median, upper, flag_lower, flag_median, flag_upper,
                                      miss] + qcols + ([miss_direction] if has_dir else [])
                              + ([target_col] if target_col else [])))
    f = forecasts[cols].copy()
    f[issue_col] = pd.to_datetime(f[issue_col])
    if f.duplicated(keys + [issue_col]).any():
        raise ValueError("forecasts must have at most one row per target and issue date")
    f = f.sort_values(keys + [issue_col]).reset_index(drop=True)
    lo, med, hi = (f[c].to_numpy(float) for c in (lower, median, upper))
    flo, fhi = (f[c].to_numpy(float) for c in (flag_lower, flag_upper))
    width = hi - lo
    ok_old = (np.isfinite(lo) & np.isfinite(med) & np.isfinite(hi) &
              np.isfinite(flo) & np.isfinite(fhi))
    g = f.groupby(keys, sort=False)
    parts = []
    k = 0
    while True:
        k += 1
        nxt = g[list(dict.fromkeys([issue_col, median, flag_median] + qcols))].shift(-k)
        age = (nxt[issue_col] - f[issue_col]).dt.days.to_numpy(float)
        in_window = np.isfinite(age) & (age <= horizon)
        if not in_window.any():
            break
        new = nxt[median].to_numpy(float)
        new_flag = nxt[flag_median].to_numpy(float)
        new_q = nxt[qcols].to_numpy(float)
        ok = (in_window & (age >= 1) & ok_old & np.isfinite(new) & np.isfinite(new_flag)
              & np.isfinite(new_q).all(axis=1))
        i = np.flatnonzero(ok)
        if not len(i):
            continue
        q_new = np.sort(new_q[i], axis=1)
        p_below = _cdf(lo[i], q_new, taus, strict=True)            # P(Y < lower)
        p_above = 1.0 - _cdf(hi[i], q_new, taus, strict=False)     # P(Y > upper)
        below, above = new_flag[i] < flo[i], new_flag[i] > fhi[i]
        out = pd.DataFrame({
            "release_date": nxt[issue_col].to_numpy()[i],
            "issue_date": f[issue_col].to_numpy()[i],
            "age": age[i].astype(np.int16),
            "miss": f[miss].to_numpy(float)[i].astype(np.float32),
            "flag": (below | above).astype(np.int8),
            "direction": np.where(above, 1, np.where(below, -1, 0)).astype(np.int8),
            "p_below": p_below.astype(np.float32),
            "p_above": p_above.astype(np.float32),
            "p_out": (p_below + p_above).astype(np.float32),
            "jump": np.where(width[i] > 0, np.abs(new[i] - med[i]) / np.where(width[i] > 0, width[i], 1.0),
                             np.nan).astype(np.float32),
        })
        if has_dir:
            md = f[miss_direction].to_numpy(float)[i]
            out["miss_below"] = np.where(np.isfinite(md), md < 0, np.nan).astype(np.float32)
            out["miss_above"] = np.where(np.isfinite(md), md > 0, np.nan).astype(np.float32)
        for key in keys:
            out[key] = f[key].to_numpy()[i]
        if target_col:
            out["lead_days"] = (pd.to_datetime(f[target_col].to_numpy()[i]) - out.release_date).dt.days.astype(np.int32)
        parts.append(out)
    if not parts:
        empty = {c: [] for c in [*keys, "release_date", "issue_date", "age", "miss", "flag", "direction",
                                 "p_below", "p_above", "p_out", "jump"]}
        if has_dir:
            empty.update(miss_below=[], miss_above=[])
        if target_col:
            empty["lead_days"] = []
        return pd.DataFrame(empty)
    return pd.concat(parts, ignore_index=True)


def age_counts(decisions: pd.DataFrame) -> pd.DataFrame:
    """Per (release date, age) counts ``n`` (graded decisions), ``y`` (misses),
    ``f`` (flags) and ``tp`` (flagged misses): enough to bootstrap over release dates.
    With direction columns, also ``f_up``/``f_down`` (upward/downward flags) and
    ``tp_up``/``tp_down`` (those whose target fell above/below the earlier interval),
    ``y_up``/``y_down`` (misses above/below)."""
    d = decisions[decisions.miss.notna()]
    y = d.miss.to_numpy() == 1
    fl = d.flag.to_numpy() == 1
    c = pd.DataFrame({"release_date": d.release_date.to_numpy(), "age": d.age.to_numpy(), "n": 1,
                      "y": y.astype(int), "f": fl.astype(int), "tp": (y & fl).astype(int)})
    if {"direction", "miss_below", "miss_above"} <= set(d):
        up, down = d.direction.to_numpy() == 1, d.direction.to_numpy() == -1
        c["f_up"], c["f_down"] = up.astype(int), down.astype(int)
        c["tp_up"] = (up & (d.miss_above.to_numpy() == 1)).astype(int)
        c["tp_down"] = (down & (d.miss_below.to_numpy() == 1)).astype(int)
        c["y_up"] = (d.miss_above.to_numpy() == 1).astype(int)
        c["y_down"] = (d.miss_below.to_numpy() == 1).astype(int)
    return c.groupby(["release_date", "age"], as_index=False).sum()


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Average precision (step-wise area under the precision-recall curve), with
    tied scores treated as one threshold; equals ``sklearn.metrics.average_precision_score``."""
    y = np.asarray(y, bool)
    score = np.asarray(score, float)
    if not y.any():
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s, yy = score[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]       # last index of each distinct score
    tps = np.cumsum(yy)[last]
    precision = tps / (last + 1)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def evaluate_by_age(
    decisions: pd.DataFrame,
    *,
    n_boot: int = 1000,
    seed: int | None = 20261121,
    rng: np.random.Generator | None = None,
    min_scored: int = 50,
    score: str | None = None,
) -> pd.DataFrame:
    """Flag and score metrics by age, with bootstrap intervals over release dates.

    Precision, false omission rate (FOR) and sensitivity get 95% percentile
    intervals from ``n_boot`` resamples of complete release dates. Directional
    precision (``prec_up``/``prec_down``: the share of upward/downward flags whose
    target fell above/below the earlier interval) gets the same intervals when the
    decisions carry directions. PR-AUC ranks decisions by ``score`` (default
    ``p_out``, falling back to ``jump``; decisions with an undefined score are excluded;
    reported only with more than ``min_scored`` scored decisions and both
    outcomes present); its no-skill value is ``base``. ``lead`` is the median
    ``lead_days`` of correctly flagged decisions. Pass ``rng`` to share one
    random stream across several calls.
    """
    rng = rng if rng is not None else np.random.default_rng(seed)
    score = score or ("p_out" if "p_out" in decisions else "jump")
    graded = decisions[decisions.miss.notna()]
    counts = age_counts(graded)
    directional = "f_up" in counts
    rows = []
    for a, q in counts.groupby("age"):
        n, y, f, tp = (q[k].to_numpy(float) for k in ("n", "y", "f", "tp"))
        if directional:
            fu, fd, tpu, tpd = (q[k].to_numpy(float) for k in ("f_up", "f_down", "tp_up", "tp_down"))
        m = len(q)
        prec, sens, fo, pu, pd_ = [], [], [], [], []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, m, m), minlength=m)
            prec.append((w @ tp) / max(w @ f, 1))
            sens.append((w @ tp) / max(w @ y, 1))
            fo.append((w @ (y - tp)) / max(w @ (n - f), 1))
            if directional:
                pu.append((w @ tpu) / max(w @ fu, 1) if w @ fu else np.nan)
                pd_.append((w @ tpd) / max(w @ fd, 1) if w @ fd else np.nan)
        N, Y, F, TP = n.sum(), y.sum(), f.sum(), tp.sum()
        d = graded[graded.age == a]
        yy, ff, sc = d.miss.to_numpy() == 1, d.flag.to_numpy() == 1, d[score].to_numpy(float)
        s_ok = np.isfinite(sc)
        pr_auc = (average_precision(yy[s_ok], sc[s_ok])
                  if s_ok.sum() > min_scored and 0 < yy[s_ok].sum() < s_ok.sum() else np.nan)
        lead = (float(np.median(d.lead_days.to_numpy()[ff & yy]))
                if "lead_days" in d and (ff & yy).any() else np.nan)
        q2 = lambda v, p: float(np.nanquantile(v, p)) if n_boot and np.isfinite(v).any() else np.nan
        extra = {}
        if directional:
            FU, FD, TPU, TPD = fu.sum(), fd.sum(), tpu.sum(), tpd.sum()
            extra = dict(base_up=q.y_up.sum() / N, base_down=q.y_down.sum() / N,
                         flag_rate_up=FU / N, prec_up=TPU / FU if FU else np.nan,
                         prec_up_lo=q2(np.array(pu, float), .025), prec_up_hi=q2(np.array(pu, float), .975),
                         flag_rate_down=FD / N, prec_down=TPD / FD if FD else np.nan,
                         prec_down_lo=q2(np.array(pd_, float), .025), prec_down_hi=q2(np.array(pd_, float), .975))
        rows.append(dict(
            age=int(a), n=int(N), releases=m, base=Y / N, flag_rate=F / N,
            precision=TP / F if F else np.nan, prec_lo=q2(prec, .025), prec_hi=q2(prec, .975),
            false_omission=(Y - TP) / (N - F) if N > F else np.nan, for_lo=q2(fo, .025), for_hi=q2(fo, .975),
            sensitivity=TP / Y if Y else np.nan, sens_lo=q2(sens, .025), sens_hi=q2(sens, .975),
            specificity=(N - Y - (F - TP)) / (N - Y) if N > Y else np.nan,
            pr_auc=pr_auc, lead=lead, **extra))
    columns = ["age", "n", "releases", "base", "flag_rate", "precision", "prec_lo", "prec_hi",
               "false_omission", "for_lo", "for_hi", "sensitivity", "sens_lo", "sens_hi",
               "specificity", "pr_auc", "lead"]
    if directional:
        columns += ["base_up", "base_down", "flag_rate_up", "prec_up", "prec_up_lo", "prec_up_hi",
                    "flag_rate_down", "prec_down", "prec_down_lo", "prec_down_hi"]
    return pd.DataFrame(rows, columns=columns)


def run_reassessment(forecasts: pd.DataFrame, *, method: str = "delphirf",
                     horizon: int = 14, n_boot: int = 1000,
                     release_dates=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reassess genuine, originally issued forecasts; grade only resolved targets.

    ``release_dates`` limits decisions to newly issued report dates in an
    operational update. Earlier forecasts remain eligible even when their
    target is not yet known. Truth is used only for the retrospective ``miss``.
    """
    required = {"method", "geo_value", "reference_date", "report_date", "target_date",
                "genuine_event", "model_available", "truth", "q0.1", "q0.5", "q0.9",
                "q0.1_working", "q0.5_working", "q0.9_working"}
    missing = required - set(forecasts)
    if missing:
        raise ValueError(f"reassessment forecasts missing columns: {sorted(missing)}")
    f = forecasts[(forecasts.method == method) &
                  parse_genuine_event(forecasts.genuine_event,
                                      source="forecast genuine_event") &
                  forecasts.model_available.fillna(False).astype(bool)].copy()
    if release_dates is not None:
        dates = pd.to_datetime(pd.Index(release_dates)).unique()
        if not len(dates):
            f = f.iloc[:0]
        else:
            recent = f[pd.to_datetime(f.report_date).isin(dates)]
            targets = recent[["geo_value", "reference_date"]].drop_duplicates()
            f = f.merge(targets, on=["geo_value", "reference_date"], how="inner")
            earliest = min(dates) - pd.Timedelta(days=horizon)
            f = f[pd.to_datetime(f.report_date).ge(earliest) &
                  pd.to_datetime(f.report_date).le(max(dates))]
    # Non-crossing quantiles within each forecast, separately on each scale.
    levels = (.01, .025, .1, .25, .5, .75, .9, .975, .99)
    for suffix in ("_working", ""):
        quantiles = [f"q{tau:g}{suffix}" for tau in levels]
        if all(column in f for column in quantiles):
            values = f[quantiles].to_numpy(float)
            ordered = np.where(np.isfinite(values).all(axis=1, keepdims=True),
                               np.sort(values, axis=1), np.nan)
            f[[f"q0.1{suffix}", f"q0.5{suffix}", f"q0.9{suffix}"]] = ordered[:, [2, 4, 6]]
    f = f.dropna(subset=["q0.1_working", "q0.5_working", "q0.9_working", "q0.1", "q0.5", "q0.9"])
    truth = pd.to_numeric(f.truth, errors="coerce").to_numpy(float)
    lower = pd.to_numeric(f["q0.1"], errors="coerce").to_numpy(float)
    upper = pd.to_numeric(f["q0.9"], errors="coerce").to_numpy(float)
    tolerance = 1e-9 * np.maximum.reduce([np.abs(truth), np.abs(lower), np.abs(upper)])
    known = np.isfinite(truth) & np.isfinite(lower) & np.isfinite(upper)
    f["miss_direction"] = np.where(known, np.where(truth < lower - tolerance, -1.0,
                                                   np.where(truth > upper + tolerance, 1.0, 0.0)), np.nan)
    f["miss"] = np.where(known, (f["miss_direction"] != 0).astype(float), np.nan)
    decisions = reassess(f, horizon=horizon, flag_lower="q0.1", flag_median="q0.5", flag_upper="q0.9")
    if release_dates is not None:
        decisions = decisions[pd.to_datetime(decisions.release_date).isin(dates)].copy()
    decisions.insert(0, "method", method)
    by_age = evaluate_by_age(decisions, n_boot=n_boot)
    return decisions, by_age


def write_reassessment(forecasts: pd.DataFrame, output, **kwargs) -> dict:
    """Write independently reproducible decisions and retrospective age summaries."""
    from pathlib import Path
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    decisions, by_age = run_reassessment(forecasts, **kwargs)
    decisions.to_csv(output / "reassessment_decisions.csv.gz", index=False, compression="gzip")
    by_age.to_csv(output / "reassessment_by_age.csv", index=False)
    return {"decisions": len(decisions), "graded_decisions": int(decisions.miss.notna().sum()),
            "decisions_file": str(output / "reassessment_decisions.csv.gz"),
            "by_age_file": str(output / "reassessment_by_age.csv")}
