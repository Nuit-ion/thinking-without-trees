"""The cloud job must stop a program that hangs: an idle GPU costs the same as a busy one."""
import sys
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("modal")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cloud"))


@pytest.mark.parametrize("script, limits, seconds", [
    ("import time; print('working', flush=True); time.sleep(120)", dict(max_silence=4), 25),
    ("import time\nfor i in range(120): print(i, flush=True); time.sleep(1)", dict(max_hours=5 / 3600), 25),
    ("import time; print('done after 1 min', flush=True); time.sleep(300)", {}, 90),
    ("print('done')", {}, 10),
])
def test_stream_never_waits_for_ever(monkeypatch, script, limits, seconds):
    import modal_app
    monkeypatch.setattr(modal_app, "vol", types.SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(modal_app, "CODE", ".")
    t = time.time()
    modal_app._stream([sys.executable, "-c", script], {}, **limits)
    assert time.time() - t < seconds
