"""Whatever happens on the rented machine, it must be switched off in the end."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("lightning_job", Path(__file__).resolve().parent.parent / "cloud" / "lightning.py")
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


JOB = job.JOBS["long"]


@pytest.fixture
def rig(monkeypatch, tmp_path):
    d = tmp_path / "data" / "runs" / JOB["run"]
    d.mkdir(parents=True)
    (d / "state.json").write_text('{"round": 25}')
    (d / "last.keras").write_text("model")
    calls = {"off": 0, "ran": []}
    monkeypatch.setattr(job, "DATA", tmp_path / "data")
    monkeypatch.setattr(job, "ROOT", tmp_path)
    monkeypatch.setattr(job.shutil, "which", lambda n: n)
    monkeypatch.setattr(job, "stop_machine", lambda: calls.update(off=calls["off"] + 1))

    def make(outcome):
        def sh(cmd, minutes, env=None):
            name = next((str(c) for c in cmd if str(c).startswith("scripts/")), "gpu")
            calls["ran"].append(name)
            return outcome(name, d)
        monkeypatch.setattr(job, "sh", sh)
    return calls, make, tmp_path


def trains(name, d):
    return True


def test_a_good_run_plays_both_matches_packs_and_switches_off(rig):
    calls, make, tmp = rig
    make(trains)
    job.run(1, False, JOB)
    assert calls["off"] == 1 and calls["ran"] == [
        "gpu", "scripts/train_rl.py", "scripts/arena.py", "scripts/eval_puzzles.py", "scripts/eval_puzzles.py",
        "scripts/arena.py", "scripts/eval_puzzles.py", "scripts/eval_puzzles.py"]
    assert (tmp / "rl_results.zip").exists()


@pytest.mark.parametrize("outcome, n_runs", [
    (lambda name, d: False, 1),                                   # the GPU is not seen
    (lambda name, d: "train_rl" not in name, 3),                  # training breaks twice: no test games
])
def test_failures_switch_off_too(rig, outcome, n_runs):
    calls, make, tmp = rig
    make(outcome)
    job.run(1, False, JOB)
    assert calls["off"] == 1 and len(calls["ran"]) == n_runs and (tmp / "rl_results.zip").exists()


def test_an_unexpected_error_switches_off(rig):
    calls, make, _ = rig

    def boom(name, d):
        raise OSError("disk full")
    make(boom)
    with pytest.raises(OSError):
        job.run(1, False, JOB)
    assert calls["off"] == 1
