"""Interval calibration and PIT diagnostics are optional parts of a run's post-assessment."""
import pandas as pd

from autodelphirf.app.cli import build_parser, main
from autodelphirf.workflow import run as workflow_run


def _calls(monkeypatch):
    calls = []

    def fake_reliability(long, config, wide=None, pool_assignments=None, mode="full"):
        calls.append(mode)
        frame = pd.DataFrame({"mode": [mode]})
        return {name: frame for name in ("calibration", "calibration_variants",
                                         "calibration_comparison", "interval_calibration",
                                         "quantile_reliability", "pit_diagnostics", "bootstrap")}

    monkeypatch.setattr(workflow_run, "run_reliability_and_calibration", fake_reliability)
    monkeypatch.setattr(workflow_run, "method_comparison_bootstrap",
                        lambda long, config: pd.DataFrame({"comparison": ["delphirf - baseline"]}))
    return calls


def test_by_default_neither_calibration_nor_pit_is_computed(monkeypatch):
    calls = _calls(monkeypatch)
    out = workflow_run.run_post_assessment(pd.DataFrame(), config=None)
    assert calls == []
    assert all(out[name].empty for name in workflow_run.CALIBRATION_OUTPUTS + workflow_run.PIT_OUTPUTS)
    assert out["bootstrap"].comparison.tolist() == ["delphirf - baseline"]


def test_pit_alone_uses_the_pit_mode(monkeypatch):
    calls = _calls(monkeypatch)
    out = workflow_run.run_post_assessment(pd.DataFrame(), config=None, pit=True)
    assert calls == ["pit"]
    assert all(out[name].empty for name in workflow_run.CALIBRATION_OUTPUTS)
    assert not out["pit_diagnostics"].empty and not out["bootstrap"].empty


def test_calibration_without_pit_drops_the_pit_tables(monkeypatch):
    calls = _calls(monkeypatch)
    out = workflow_run.run_post_assessment(pd.DataFrame(), config=None, calibration=True)
    assert calls == ["full"]
    assert not out["calibration"].empty
    assert out["pit_diagnostics"].empty and out["quantile_reliability"].empty


def test_cli_options_default_off_for_run_and_update():
    parser = build_parser()
    run = parser.parse_args(["run", "--config", "x.json"])
    assert (run.calibration, run.pit) == (False, False)
    run = parser.parse_args(["run", "--config", "x.json", "--calibration", "--pit"])
    assert (run.calibration, run.pit) == (True, True)
    update = parser.parse_args(["update", "--raw-config", "x.json", "--pit"])
    assert (update.calibration, update.pit) == (False, True)


def test_calibration_cannot_be_combined_with_no_post_assessment(tmp_path, capsys):
    status = main(["run", "--config", str(tmp_path / "x.json"), "--no-post-assessment",
                   "--calibration"])
    assert status == 2
    assert "--no-post-assessment" in capsys.readouterr().err
