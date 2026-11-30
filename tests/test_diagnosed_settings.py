"""Diagnosed DelphiRF settings: reference-axis feature lags and active release weekdays."""
from __future__ import annotations

import pandas as pd
import pytest

from autodelphirf.pre_diagnosis.archive import _reference_axis_feature_lags


def archive(step_days: int, n: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2024-01-06", periods=n, freq=f"{step_days}D")
    return pd.DataFrame({"geo_value": pd.Categorical(["a"] * n + ["b"] * n),
                         "reference_date": list(dates) * 2})


@pytest.mark.parametrize("step, expected", [(1, [1, 7]), (7, [7, 14]), (3, [3, 6])])
def test_feature_lags_by_reference_spacing(step, expected):
    cadence, lags = _reference_axis_feature_lags(archive(step))
    assert cadence == step
    assert lags == expected


def test_active_weekday_threshold_is_half_the_uniform_share():
    from autodelphirf.pre_diagnosis.diagnosis import ACTIVE_WEEKDAY_SHARE, weekday_groups_from_share
    assert ACTIVE_WEEKDAY_SHARE == pytest.approx(1 / 14)
    # NHSN's observed report-date shares: only Wednesday and Friday are release days.
    nhsn = {"Mon": .037, "Tue": .0185, "Wed": .4691, "Thu": .0309, "Fri": .4321, "Sat": .0123}
    assert weekday_groups_from_share(nhsn, "daily") == {"Wed": ["Wed"], "Fri": ["Fri"]}
    # CHNG releases every day: the fixed Monday and weekend contrast.
    chng = {d: 1 / 7 for d in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")}
    assert weekday_groups_from_share(chng, "daily") == {"Mon": ["Mon"], "Weekends": ["Sat", "Sun"]}
