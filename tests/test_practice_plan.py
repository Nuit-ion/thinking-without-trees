"""The jobs of step 7 (kaggle/push_practice.py): every option exists, and the TPU job takes the right way through its steps, whatever the marks say."""
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))
import push_practice  # noqa: E402
from push_practice import PLANS  # noqa: E402

NEW, OLD_ON = ["practised_wins", "practised_vs_best"], ["fair_wins4", "fair4_vs_best"]


@pytest.mark.parametrize("passed, lesson, hours, want", [
    (True, 0, 3.0, NEW),                 # mark 1 reached: planner and match with the new network
    (False, 0, 3.0, OLD_ON),             # missed: the best player learns on with the rest of the hours
    (None, 0, 3.0, OLD_ON),              # the marks never came to an end
    (True, 1, 0.5, OLD_ON),              # the lesson failed: no marks, and the hours go to the best player
    (True, 0, 7.8, NEW[1:]),             # no time to learn: the planner plays as it is
])
def test_way_through(tmp_path, passed, lesson, hours, want):
    code = (ROOT / "kaggle/practice/practice_kernel.py").read_text(encoding="utf-8")
    loop = code[code.index("bad, stopped = 0, False"):code.index('for d in ("code", "sf"):')]
    mark, ran = tmp_path / "runs/practised/mark.json", []
    mark.parent.mkdir(parents=True)

    class Run:
        TimeoutExpired = subprocess.TimeoutExpired

        @staticmethod
        def run(cmd, env, cwd, timeout):
            script, rc = Path(cmd[2]).name, 0
            assert (ROOT / "scripts" / script).exists() and timeout > 0
            assert not any("{" in x for x in cmd)
            ran.append((script, cmd))
            if script == "train_base.py":
                rc = lesson
            if script == "test_base.py" and passed is not None:
                mark.write_text(json.dumps({"passed": passed}))
            return subprocess.CompletedProcess(cmd, rc)
    exec(loop, dict(PLAN=PLANS["tpu"][2], T0=time.time() - 3600 * hours, data=str(tmp_path), root=str(ROOT), env={}, say=lambda *a: None, os=os, json=json, glob=glob,
                    sys=sys, time=time, subprocess=Run))
    names = [cmd[cmd.index(k) + 1] for script, cmd in ran for k in ("--run", "--name") if k in cmd]
    assert names == want
    assert ("test_base.py" in [s for s, _ in ran]) == (not lesson)
    for script, cmd in ran:
        if "--config" in cmd:
            cfg = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text())
            assert cfg["arms"]["A"][2] == "fair_wins3/best.npz" and bool(cfg.get("lead")) == (cmd[cmd.index("--run") + 1] == "practised_wins")
            assert 0 < float(cmd[cmd.index("--max-hours") + 1]) <= 7.9 - hours + 1e-3
        if script == "duel_planners.py":
            assert ("--new-judge" in cmd) == ("practised_vs_best" in cmd) and cmd[cmd.index("--old") + 1].endswith("fair_wins3/best.npz")


@pytest.mark.parametrize("plan", list(PLANS))
def test_every_option_exists(plan, monkeypatch):
    """A misspelt option would only show after a day in the queue."""
    monkeypatch.setattr(push_practice, "exists", lambda kernel: kernel.endswith("learn-jump-small"))
    small = push_practice.in_small(plan)
    for machine, limit, p in (PLANS[plan], small):
        for s in p["steps"]:
            source = (ROOT / "scripts" / s["script"]).read_text(encoding="utf-8")
            assert [x for x in s["args"] if str(x).startswith("--") and f'"{x}"' not in source] == []
            assert s.get("until", 0) < limit / 60
    assert small[0] == "cpu" and not small[2]["needs"] and not any("after" in s or "unless" in s for s in small[2]["steps"])
    assert [k for k in small[2]["from"] if k.endswith("-small")] == ([push_practice.ME + "learn-jump-small"] if plan == "mark" else [])
