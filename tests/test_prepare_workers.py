"""prepare_workers: locations prepared in parallel give the same triangles as in turn."""
from __future__ import annotations

import gzip
import json
from types import SimpleNamespace

import pytest

from autodelphirf.app import cli
from autodelphirf.pre_diagnosis import preparation

from conftest import archive_frame
from test_end_to_end import requires_delphirf


def test_the_r_bridge_gets_the_worker_count_only_above_one(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(preparation, "rscript_executable", lambda: "Rscript")
    monkeypatch.setattr(preparation.subprocess, "run",
                        lambda command, check=False: commands.append(command) or SimpleNamespace(returncode=0))
    for workers in (1, 3):
        spec = SimpleNamespace(output_dir=tmp_path / f"w{workers}", prepare_workers=workers,
                               to_r_spec=lambda: {})
        preparation.run_r_bridge(spec)
    assert len(commands[0]) == 3
    assert commands[1][-1] == "3" and len(commands[1]) == 4


def test_the_raw_config_rejects_a_non_positive_worker_count(tmp_path):
    import argparse
    path = tmp_path / "raw.json"
    path.write_text(json.dumps({"name": "x", "archive": "a.csv", "prepare_workers": 0}))
    with pytest.raises(ValueError, match="prepare_workers must be a positive integer"):
        cli._load_raw_config(argparse.Namespace(raw_config=str(path)))


@pytest.mark.slow
@requires_delphirf
def test_parallel_preparation_writes_the_same_files(tmp_path):
    archive = tmp_path / "archive.csv"
    archive_frame(days=120, max_lag=30).to_csv(archive, index=False)
    outputs = {}
    for workers in (1, 2):
        config = tmp_path / f"raw{workers}.json"
        config.write_text(json.dumps({
            "name": "par", "archive": str(archive), "work_dir": f"work{workers}",
            "preprocessing": {"target_lag": 21}, "prepare_workers": workers}))
        assert cli.main(["prepare", "--raw-config", str(config)]) == 0
        folder = tmp_path / f"work{workers}" / "par"
        outputs[workers] = {
            path.name: (gzip.open(path).read() if path.suffix == ".gz" else path.read_bytes())
            for path in folder.iterdir()
            if path.name not in ("preparation.json", "raw_source.txt")}
    assert len([name for name in outputs[1] if name.endswith(".csv.gz")]) >= 2
    assert outputs[1] == outputs[2]
