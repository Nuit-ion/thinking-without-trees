"""Which boards decide a dream, and how wrong is the network there (scripts/check_decisive.py)? With a made-up network and the real Stockfish."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import check_decisive as cd  # noqa: E402
import make_practice  # noqa: E402
import record_wider as rw  # noqa: E402
from chessr import encoding as enc, paths, wider  # noqa: E402
from test_check_mistakes import RULE, record  # noqa: E402, F401
from test_record_wider import made_up  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(paths.stockfish_path()).exists(), reason="no Stockfish here")


def test_from_end_to_end(record, monkeypatch, capsys):                                             # noqa: F811
    folder, d = record
    monkeypatch.setattr(rw, "looker", lambda a: made_up)
    monkeypatch.setattr(paths, "RUNS", folder)
    monkeypatch.setattr(sys, "argv", ["check_decisive.py", "--record", str(folder / "eight"), "--judge", "made up", "--think", str(folder / "rule.json"), "--nodes", "400", "--workers", "2", "--n", "12"])
    kept = {}
    monkeypatch.setattr(cd, "chosen_boards", lambda *a, _f=cd.chosen_boards, **k: kept.setdefault("rows", _f(*a, **k)))
    cd.main()
    said, x = capsys.readouterr().out, dict(np.load(folder / "decisive/decisive_0.npz"))
    assert all(k in said for k in (*cd.KINDS, "the move played"))
    n = np.bincount(x["kind"], minlength=3)
    assert 8 * 12 <= n[0] <= 10 * 12 and n[1] <= 6 * 12 and n[2] <= 6 * 12 and min(n[1:]) > 3 * 12
    make_practice._start(400, 32, False)
    for j, (kind, i, path, value, doubt, weight, side) in enumerate(kept["rows"]):
        b = cd.after(enc.decode_board(d["tokens"][x["index"][i]]), path)
        w, e, *_ = (y[0] for y in made_up(enc.encode_board(b)[None], [enc.legal_move_indices(b)]))    # what the network says there, and for whom
        ours = len(path) % 2 == 0
        assert value == pytest.approx(w if ours else 1 - w, abs=1e-6) and doubt == pytest.approx(e, abs=1e-6)
        assert kind == 0 and len(path) <= 3 or len(path) % 2 == 1
        if j % 9 == 0:
            make_practice.ENGINE.say("ucinewgame")
            v = make_practice.ask(b.fen(), 400)[0]
            assert x["truth"][j] == pytest.approx(v if ours else 1 - v, abs=1e-6)
    heavy = [r for r in kept["rows"] if r[0] == 1]
    assert np.mean([r[5] for r in heavy]) > 2 * np.mean([r[5] for r in kept["rows"] if r[0] == 2]) and {r[6] for r in heavy} == {1, 2}


def test_the_numbers_it_tells():
    rng, n = np.random.default_rng(0), 30000
    d = {"kind": rng.integers(0, 3, n), "position": rng.integers(0, 500, n), "depth": rng.integers(1, 9, n), "truth": rng.random(n), "doubt": np.full(n, 0.05), "side": rng.integers(0, 3, n)}
    d["value"] = d["truth"] + np.where(d["kind"] == 1, 0.03, 0) + rng.normal(0, 0.05, n)
    lines = cd.told(d, rng.integers(0, 90, 500)).splitlines()
    assert "off by 5.0" in lines[0] or "off by 4.9" in lines[0]
    assert "off by 5.8" in lines[1] and "on average +3.0" in lines[1] or "+2.9" in lines[1]
