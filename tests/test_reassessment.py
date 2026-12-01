import numpy as np
import pandas as pd
import pytest

from autodelphirf.post_assessment.reassessment import (
    age_counts, average_precision, evaluate_by_age, reassess)


def _forecasts():
    # One target, daily issues on days 0..3; intervals of width 2 around the median.
    issue = pd.to_datetime(["2022-01-01", "2022-01-02", "2022-01-03", "2022-01-04"])
    med = np.array([0.0, 0.5, 3.0, 3.5])
    return pd.DataFrame({
        "geo_value": "ca", "reference_date": pd.Timestamp("2021-12-31"), "report_date": issue,
        "q0.1_working": med - 1, "q0.5_working": med, "q0.9_working": med + 1,
        "miss": [1.0, 1.0, 0.0, np.nan], "target_date": pd.Timestamp("2022-03-01")})


def test_reassess_pairs_flags_and_scores():
    d = reassess(_forecasts(), horizon=2).sort_values(["issue_date", "age"]).reset_index(drop=True)
    # pairs within 2 days: (0,1),(0,2),(1,2),(1,3),(2,3)
    assert list(d.age) == [1, 2, 1, 2, 1]
    # day0 interval [-1,1]: new medians 0.5 (inside), 3.0 (outside)
    # day1 interval [-0.5,1.5]: 3.0 outside, 3.5 outside; day2 interval [2,4]: 3.5 inside
    assert list(d.flag) == [0, 1, 1, 1, 0]
    assert np.allclose(d.jump, [0.25, 1.5, 1.25, 1.5, 0.25])
    assert list(d.lead_days[:2]) == [58, 57]
    assert d.miss.notna().all()          # the last forecast (miss unknown) is never the earlier one


def test_horizon_excludes_older_pairs_and_same_day():
    d = reassess(_forecasts(), horizon=1)
    assert set(d.age) == {1}
    assert len(d) == 3


def test_zero_width_interval_has_flag_but_no_score():
    f = _forecasts()
    f.loc[0, ["q0.1_working", "q0.9_working"]] = 0.0
    d = reassess(f, horizon=1)
    row = d[d.issue_date == pd.Timestamp("2022-01-01")].iloc[0]
    assert row.flag == 1 and np.isnan(row.jump)


def test_boundary_is_not_flagged():
    f = _forecasts()
    f.loc[1, "q0.5_working"] = 1.0          # exactly on day-0 upper bound
    d = reassess(f, horizon=1)
    assert d[d.issue_date == pd.Timestamp("2022-01-01")].flag.iloc[0] == 0


def test_duplicate_issue_rows_rejected():
    f = pd.concat([_forecasts(), _forecasts().iloc[:1]])
    with pytest.raises(ValueError):
        reassess(f)


def test_average_precision_matches_definition_with_ties():
    y = np.array([1, 0, 1, 1, 0, 0])
    s = np.array([.9, .9, .7, .3, .3, .1])
    # thresholds .9: P=1/2,R=1/3; .7: P=2/3,R=2/3; .3: P=3/5,R=1; .1: P=1/2,R=1
    assert average_precision(y, s) == pytest.approx(1/3 * .5 + 1/3 * 2/3 + 1/3 * .6)
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    yy, ss = rng.integers(0, 2, 500), np.round(rng.random(500), 2)
    assert average_precision(yy, ss) == pytest.approx(sk.average_precision_score(yy, ss))


def test_evaluate_by_age_counts_and_rates():
    d = reassess(_forecasts(), horizon=2)
    c = age_counts(d)
    assert c.n.sum() == len(d)
    e = evaluate_by_age(d, n_boot=20).set_index("age")
    # age 1 decisions: (0,1) miss1 flag0, (1,2) miss1 flag1, (2,3) miss0 flag0
    assert e.loc[1, "n"] == 3 and e.loc[1, "base"] == pytest.approx(2/3)
    assert e.loc[1, "precision"] == 1.0 and e.loc[1, "false_omission"] == pytest.approx(.5)
    assert e.loc[1, "sensitivity"] == pytest.approx(.5) and e.loc[1, "specificity"] == 1.0
    assert e.loc[1, "lead"] == 58 - 1


def test_flag_uses_reporting_scale_and_score_working_scale():
    f = _forecasts()
    # reporting scale y = exp(z) - 1, except the day-1 median sits exactly on the day-0 upper bound
    for tau in ("0.1", "0.5", "0.9"):
        f[f"q{tau}"] = np.exp(f[f"q{tau}_working"]) - 1
    f.loc[1, "q0.5"] = f.loc[0, "q0.9"]                  # an exact reporting-scale tie: not flagged
    f.loc[1, "q0.5_working"] = 1.0 + 1e-12               # the working value just over the bound
    d = reassess(f, horizon=1, flag_lower="q0.1", flag_median="q0.5", flag_upper="q0.9")
    first = d[d.issue_date == pd.Timestamp("2022-01-01")].iloc[0]
    assert first.flag == 0
    assert np.isclose(first.jump, (1.0 + 1e-12) / 2)     # J from the working-scale columns
    assert reassess(f, horizon=1)[lambda x: x.issue_date == pd.Timestamp("2022-01-01")].flag.iloc[0] == 1


def test_probability_scores_and_direction():
    # three-quantile forecasts (no nine-level columns): CDF interpolated between 0.1, 0.5 and 0.9
    d = reassess(_forecasts(), horizon=1).sort_values("issue_date").reset_index(drop=True)
    # (0,1): earlier [-1,1]; new quantiles [-0.5,0.5,1.5]. P(Y<-1)=0.1 (held below the first level),
    #        P(Y>1) = 1 - (0.5 + 0.5*0.4) = 0.3
    assert d.p_below[0] == pytest.approx(.1) and d.p_above[0] == pytest.approx(.3)
    assert d.p_out[0] == pytest.approx(.4)
    # (1,2): earlier [-0.5,1.5]; new [2,3,4] lies wholly above: P(Y<-0.5)=0.1, P(Y>1.5)=0.9
    assert d.p_below[1] == pytest.approx(.1) and d.p_above[1] == pytest.approx(.9)
    assert list(d.direction) == [0, 1, 0]
    # the flag is max(p_below, p_above) > 0.5 away from ties
    assert list(d.flag) == list((np.maximum(d.p_below, d.p_above) > .5).astype(int))


def test_nine_level_quantiles_are_used_when_present():
    f = _forecasts()
    for tau in (.01, .025, .1, .25, .5, .75, .9, .975, .99):
        z = {.01: -2.5, .025: -2.0, .1: -1.0, .25: -.5, .5: 0., .75: .5, .9: 1.0, .975: 2.0, .99: 2.5}[tau]
        f[f"q{tau:g}_working"] = f["q0.5_working"] + z
    d = reassess(f, horizon=1).sort_values("issue_date").reset_index(drop=True)
    # (0,1): earlier [-1,1]; new median 0.5, so -1 sits at new offset -1.5: between 0.025 (-2) and 0.1 (-1)
    assert d.p_below[0] == pytest.approx(.025 + .5 * (.1 - .025))
    # +1 sits at new offset +0.5 = the 0.75 level
    assert d.p_above[0] == pytest.approx(.25)


def test_directional_precision():
    f = _forecasts()
    f["miss_direction"] = [1.0, -1.0, 0.0, np.nan]
    d = reassess(f, horizon=2)
    assert {"miss_below", "miss_above"} <= set(d)
    e = evaluate_by_age(d, n_boot=10).set_index("age")
    # age 1: one upward flag, (1,2), whose earlier miss was below -> upward precision 0
    assert e.loc[1, "flag_rate_up"] == pytest.approx(1/3) and e.loc[1, "prec_up"] == 0.0
    assert np.isnan(e.loc[1, "prec_down"])
    # age 2: upward flags (0,2) [miss above] and (1,3) [miss below] -> upward precision 1/2
    assert e.loc[2, "prec_up"] == pytest.approx(.5)


def _two_forecasts(lo, hi, new_q):
    """Day 0 has 80% interval [lo, hi]; day 1 has nine working-scale quantiles new_q.
    Returns the single (day 0, day 1) decision."""
    levels = (.01, .025, .1, .25, .5, .75, .9, .975, .99)
    mid = (lo + hi) / 2
    old_q = [lo, lo, lo, mid, mid, mid, hi, hi, hi]       # only q0.1/q0.9 of day 0 matter
    f = pd.DataFrame({"geo_value": "ca", "reference_date": pd.Timestamp("2021-12-31"),
                      "report_date": pd.to_datetime(["2022-01-01", "2022-01-02"]),
                      "miss": [1.0, 0.0], "target_date": pd.Timestamp("2022-03-01")})
    for tau, z0, z1 in zip(levels, old_q, new_q):
        f[f"q{tau:g}_working"] = [z0, z1]
    return reassess(f, horizon=1).iloc[0]


def test_degenerate_updated_forecast_has_small_tails_on_both_sides():
    zero = [0.0] * 9
    # an earlier upper bound at the point mass: P(Y > 0) = 1 - 0.99, not 0.99
    d = _two_forecasts(-1.0, 0.0, zero)
    assert d.p_below == pytest.approx(.01) and d.p_above == pytest.approx(.01)
    assert d.p_out == pytest.approx(.02)
    # an earlier lower bound at the point mass: P(Y < 0) = 0.01
    d = _two_forecasts(0.0, 1.0, zero)
    assert d.p_below == pytest.approx(.01) and d.p_above == pytest.approx(.01)


def test_partly_repeated_quantiles_use_left_and_right_limits():
    q = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]      # point mass at 0 up to the median
    d = _two_forecasts(0.0, 2.0, q)
    assert d.p_below == pytest.approx(.01)                 # P(Y < 0): below the repeated block
    assert d.p_above == pytest.approx(1 - .9)              # P(Y > 2): 2 is the 0.9 quantile
    d = _two_forecasts(-1.0, 0.0, q)
    assert d.p_above == pytest.approx(.5)                  # P(Y > 0) = 1 - P(Y <= 0) = 1 - 0.5


def test_score_quantiles_are_sorted_and_validated():
    f = _forecasts()
    pairs = [(.1, "q0.1_working"), (.5, "q0.5_working"), (.9, "q0.9_working")]
    a = reassess(f, horizon=2, score_quantiles=pairs)
    b = reassess(f, horizon=2, score_quantiles=pairs[::-1])
    assert np.allclose(a.p_below, b.p_below) and np.allclose(a.p_above, b.p_above)
    for bad in ([(.1, "q0.1_working"), (.1, "q0.5_working")],
                [(0.0, "q0.1_working"), (.5, "q0.5_working")],
                [(.5, "q0.5_working"), (1.0, "q0.9_working")],
                [(.5, "q0.5_working")]):
        with pytest.raises(ValueError):
            reassess(f, horizon=2, score_quantiles=bad)


def test_pr_auc_ranks_by_p_out_not_jump():
    n = 60
    miss = np.r_[np.ones(n // 2), np.zeros(n // 2)]
    d = pd.DataFrame({
        "release_date": pd.Timestamp("2022-01-02") + pd.to_timedelta(np.arange(n) % 6, "D"),
        "age": 1, "miss": miss, "flag": 0,
        "p_out": np.linspace(1, 0, n),                # misses ranked first: AP = 1
        "jump": np.linspace(0, 1, n)})                 # misses ranked last
    e = evaluate_by_age(d, n_boot=0).iloc[0]
    assert e.pr_auc == pytest.approx(1.0)
    by_jump = evaluate_by_age(d, n_boot=0, score="jump").iloc[0].pr_auc
    assert by_jump == pytest.approx(average_precision(miss, d.jump.to_numpy())) and by_jump < .6
