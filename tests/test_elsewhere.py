"""kaggle/elsewhere.py fetches a job's input on a machine that is not Kaggle's: here from a small server of our own."""
import functools
import http.server
import sys
import threading
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle"))
import elsewhere  # noqa: E402


@pytest.fixture
def server(tmp_path):
    made = tmp_path / "there"
    made.mkdir()
    (made / "rows.npz").write_bytes(bytes(range(256)) * 999)
    with zipfile.ZipFile(made / "set.zip", "w") as z:
        for i in range(20):
            z.writestr(f"part{i % 3}/file{i}", f"{i}" * 50)
    with zipfile.ZipFile(made / "evil.zip", "w") as z:
        z.writestr("../outside", "x")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(made)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def test_fetch(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(elsewhere, "HERE", tmp_path / "here")
    monkeypatch.setattr(elsewhere.time, "sleep", lambda s: None)
    secret = "?signature=secret"
    rows = {"notebooks/me/job/data/practice8/rows.npz": "rows.npz", "datasets/me/set.zip": "set.zip", "datasets/me/evil.zip": "evil.zip", "notebooks/me/job/gone": "gone"}
    (tmp_path / "list").write_text("".join(f"{k}\t{server}/{v}{secret}\n" for k, v in rows.items()))
    with pytest.raises(SystemExit) as e:
        elsewhere.fetch(str(tmp_path / "list"))
    said = capsys.readouterr().out
    assert e.value.code == 1 and "2 of 4 files" in said and "gone" in said and "secret" not in said
    got = tmp_path / "here/input"
    assert (got / "notebooks/me/job/data/practice8/rows.npz").read_bytes() == bytes(range(256)) * 999
    assert sorted(f.name for f in (got / "datasets/me/set").rglob("file*")) == sorted(f"file{i}" for i in range(20)) and (got / "datasets/me/set/part1/file7").read_text() == "7" * 50
    assert not (got / "datasets/me/set.zip").exists() and not (got / "datasets/me/outside").exists() and not (got / "datasets/me/evil").exists()
    # once more: what is there stays as it is, and is not fetched again
    (tmp_path / "list").write_text("".join(f"{k}\t{server}/{rows[k]}\n" for k in list(rows)[:2]))
    with pytest.raises(SystemExit) as e:
        elsewhere.fetch(str(tmp_path / "list"))
    assert e.value.code == 0 and "0.00 GB fetched" in capsys.readouterr().out
    elsewhere.state()
    assert "running: nothing" in capsys.readouterr().out
