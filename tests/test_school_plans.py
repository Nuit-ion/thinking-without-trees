"""The jobs on Kaggle (kaggle/school/job.py, kaggle/push_school.py): a step's minutes count from the start of the job, so later steps need later ends, and the machine must stay long enough for all of them."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "kaggle/school"), str(ROOT / "kaggle")]
import job  # noqa: E402
import push_school  # noqa: E402


@pytest.mark.parametrize("name", sorted(push_school.PLANS))
def test_every_step_has_its_time(name):
    machine, limit, given = push_school.PLANS[name]
    ends = [s["minutes"] for s in job.PLANS[name]["steps"]]
    assert ends == sorted(ends) and ends[-1] < limit, (ends, limit)
    assert machine in ("cpu", "gpu", "tpu", "own") and all((ROOT / "scripts" / s["script"]).exists() for s in job.PLANS[name]["steps"])


def test_every_plan_has_a_machine():
    assert set(job.PLANS) - set(push_school.PLANS) == {"wide", "wins-tpu"}              # both have run under the name "wins"


def last(args, name):
    return str(args[len(args) - args[::-1].index(name)])


def test_a_second_attempt():
    """Ended by the machine: everything that is extra goes, all rows stay. A failure of its own: half the rows as well, in portions that divide them, and smaller steps."""
    args = ["--shape", "32,24,16", "--portions", "8,4,1", "--lr", 1e-4, "--pool", 4, "--glance", 2, "--often", 4]
    for times, rows, ways, rate in ((0, "32,24,16", "1", 1e-4), (1, "16,12,8", "4,2,1", 1e-4 * 0.5 ** 0.5), (2, "8,6,4", "2,1", 5e-5)):
        more = [str(x) for x in args + job.smaller(args, times)]
        assert (last(more, "--shape"), last(more, "--portions")) == (rows, ways) and abs(float(last(more, "--lr")) / rate - 1) < 0.01
        assert [last(more, x) for x in ("--pool", "--glance", "--often")] == ["1", "1", "1"]


@pytest.mark.parametrize("ends, halved", [((-9, 0), [0]), ((-9, -9, 0), [0, 1]), ((1, 0), [1]), ((1, 1, 0), [1, 2]), ((-9, 1, 1, 0), [0, 1, 2]), ((0,), [])])
def test_how_often_the_rows_are_halved(monkeypatch, ends, halved):
    calls, results = [], iter(ends)
    monkeypatch.setattr(job, "prepare", lambda plan: ({"STOCKFISH": "there"}, {}))
    monkeypatch.setattr(job, "smaller", lambda args, times: calls.append(times) or [])
    monkeypatch.setattr(job, "run", lambda s, env, more=(): next(results))
    monkeypatch.setattr(job.time, "sleep", lambda s: None)
    monkeypatch.setattr(job.glob, "glob", lambda *a, **k: [])
    monkeypatch.setattr(job.shutil, "rmtree", lambda *a, **k: None)
    monkeypatch.setitem(job.PLANS, "trying", {"steps": [{"script": "school.py", "args": ["--run", "nowhere"], "minutes": 10 ** 6, "again": True}]})
    monkeypatch.setattr(sys, "argv", ["job.py", "trying"])
    job.main()
    assert calls == halved
