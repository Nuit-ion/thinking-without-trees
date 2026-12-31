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
    assert machine in ("cpu", "gpu", "tpu") and all((ROOT / "scripts" / s["script"]).exists() for s in job.PLANS[name]["steps"])


def test_every_plan_has_a_machine():
    assert set(job.PLANS) - set(push_school.PLANS) == {"wide", "wins-tpu"}              # both have run under the name "wins"
