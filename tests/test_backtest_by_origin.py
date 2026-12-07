"""A backtest run one origin at a time: pools, fits and predictions per origin, stitched at the end."""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import autodelphirf.workflow.methods as methods


def _config(**extra):
    return SimpleNamespace(revroute_min_pool_rows=0, revroute_pool_rule="quantile_adaptive",
                           revroute_pool_workers=1, revroute_pool_resolution=0.0,
                           backtest_by_origin=True, **extra)


def test_each_origin_is_pooled_fitted_and_written_before_the_next(tmp_path, monkeypatch):
    schedule = pd.DataFrame({"test_date": pd.date_range("2022-01-01", periods=3, freq="30D")})
    events = []

    def fake_pools(prepared, schedule_part, output, *, preserve_existing, progress_total, **options):
        events.append(("pools", len(schedule_part), preserve_existing, progress_total))
        current = Path(options["current_output"])
        current.write_text("fold,geo_value,lag,pool,threshold,tau\n")
        return current

    def fake_fit(config, prepared, schedule_part, labels, part, *, pools, model_dir, latest_fold,
                 origin_dir, save_models):
        assert save_models is True          # models are saved by default
        fold = int(schedule_part.fold_id.iloc[0])
        assert Path(pools).name == f"origin_{fold:03d}.pools.csv"
        events.append(("fit", fold, latest_fold, Path(origin_dir).name))
        # Origin 2 has an extra column and a dropped row; values keep R's text.
        rows = {"method": ["RevRoute DelphiRF"], "fold": [fold], "q0.5": ["1.10"]}
        if fold == 2:
            rows["q0.5_working"] = ["0.0953101798043249"]
        pd.DataFrame(rows).to_csv(part, index=False, compression="gzip")
        pd.DataFrame({"fold": [fold], "seconds": [fold * 1.5]}).to_csv(str(part) + ".fold_seconds.csv", index=False)
        pd.DataFrame({"fold": [fold] * (fold == 2), "reason": ["missing"] * (fold == 2)}).to_csv(
            str(part) + ".dropped_test_rows.csv", index=False)
        pd.DataFrame(columns=["fold", "error"]).to_csv(str(part) + ".fit_failures.csv", index=False)
        return part, 10.0 * fold, {"fit_failure_count": 0, "dropped_test_row_count": int(fold == 2),
                                   "dropped_test_rows_by_reason": {"missing": 1} if fold == 2 else {},
                                   "fitting_seconds_total": fold * 1.5, "taus": [0.5]}

    monkeypatch.setattr(methods, "prepare_revroute_delphirf", fake_pools)
    monkeypatch.setattr(methods, "train_delphirf", fake_fit)
    output = tmp_path / "_delphirf_predictions.csv.gz"
    with pytest.warns(RuntimeWarning, match="left 1 test row"):  # once, for all origins
        path, seconds, provenance = methods.train_requested_delphirf(
            _config(), pd.DataFrame(), schedule, ("delphirf",), output)
    assert events == [("pools", 1, False, 3), ("fit", 1, 3, output.name + ".by_origin"),
                      ("pools", 2, True, 3), ("fit", 2, 3, output.name + ".by_origin"),
                      ("pools", 3, True, 3), ("fit", 3, 3, output.name + ".by_origin")]
    assert path == output and seconds == 60.0
    combined = pd.read_csv(output, dtype=str, keep_default_na=False)
    assert combined.fold.tolist() == ["1", "2", "3"]
    assert combined["q0.5"].tolist() == ["1.10"] * 3  # text kept as written
    assert combined["q0.5_working"].tolist() == ["", "0.0953101798043249", ""]
    assert pd.read_csv(str(output) + ".fold_seconds.csv").seconds.tolist() == [1.5, 3.0, 4.5]
    assert len(pd.read_csv(str(output) + ".dropped_test_rows.csv")) == 1
    recorded = json.loads(Path(str(output) + ".provenance.json").read_text())
    assert recorded["dropped_test_row_count"] == 1 and recorded["fitting_seconds_total"] == 9.0
    assert recorded["dropped_test_rows_by_reason"] == {"missing": 1}
    assert recorded["fit_status"] == "complete" and recorded["backtest_by_origin"] is True
    assert provenance["primary_method_id"] == methods.PRIMARY_METHOD_ID
    by_origin = sorted(p.name for p in Path(str(output) + ".by_origin").glob("origin_*.csv.gz"))
    assert by_origin == ["origin_001.csv.gz", "origin_002.csv.gz", "origin_003.csv.gz"]
    assert not list(Path(str(output) + ".by_origin").glob("*.pools.csv"))


@pytest.mark.parametrize("model_mode, extra", [("auto", {}), ("train", {"unresolved_only": True})])
def test_updates_keep_the_single_run(tmp_path, monkeypatch, model_mode, extra):
    calls = []
    monkeypatch.setattr(methods, "_train_by_origin", lambda *a, **k: calls.append("by origin"))
    monkeypatch.setattr(methods, "prepare_revroute_delphirf", lambda *a, **k: tmp_path / "p.csv")
    monkeypatch.setattr(methods, "train_delphirf",
                        lambda *a, **k: (tmp_path / "o.csv.gz", 1.0, {}))
    methods.train_requested_delphirf(_config(), pd.DataFrame(), pd.DataFrame(), ("delphirf",),
                                     tmp_path / "o.csv.gz", model_mode=model_mode, **extra)
    assert calls == []


def test_the_setting_defaults_to_off_and_must_be_a_boolean(tmp_path):
    from autodelphirf.core.config import load_dataset_config, write_resolved_config
    base = {"name": "x", "prepared_dir": "p", "output_dir": "o", "model_methods": ["delphirf"]}
    path = tmp_path / "d.json"
    path.write_text(json.dumps(base))
    assert load_dataset_config(path).backtest_by_origin is False
    path.write_text(json.dumps({**base, "backtest_by_origin": True}))
    config = load_dataset_config(path)
    assert config.backtest_by_origin is True
    assert json.loads(write_resolved_config(config, tmp_path / "r.json").read_text())["backtest_by_origin"] is True
    path.write_text(json.dumps({**base, "backtest_by_origin": "yes"}))
    with pytest.raises(ValueError, match="backtest_by_origin"):
        load_dataset_config(path)
