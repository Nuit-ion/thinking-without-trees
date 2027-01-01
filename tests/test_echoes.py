"""Does what one line of a dream has found out help in the others (scripts/echoes.py)? With made-up networks: one that says anything, and one for which some moves are strong wherever they are played."""
import json
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import check_mistakes as cm  # noqa: E402
import echoes as ec  # noqa: E402
import record_wider as rw  # noqa: E402
from chessr import encoding as enc, paths  # noqa: E402
from test_check_mistakes import RULE, record  # noqa: E402, F401
from test_record_wider import made_up, says  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(paths.stockfish_path()).exists(), reason="no Stockfish here")


def run(monkeypatch, folder, network, *more):
    monkeypatch.setattr(rw, "looker", lambda a: network)
    monkeypatch.setattr(paths, "RUNS", folder)
    monkeypatch.setattr(sys, "argv", ["echoes.py", *map(str, more)])
    ec.main()


def test_every_board_is_what_a_plain_walk_finds(record, monkeypatch):                              # noqa: F811
    folder, d = record
    run(monkeypatch, folder, made_up, "think", "--record", folder / "eight", "--think", folder / "rule.json", "--price", 0.2, "--rounds", 6, "--n", 6, "--block", 4, "--run", "walk", "--wide", 9)
    seen = 0
    for index, group, boards in ec.trees(folder / "walk", folder / "rule.json"):
        assert group == d["group"][index] and len(boards) > 60
        for path, x in boards.items():
            b = enc.decode_board(d["tokens"][index])
            us = b.turn
            for m in path:
                b.push(enc.index_to_move(m, b.turn))
            v, e, six, lp = says(b, b.turn == us)
            assert x.ours == (b.turn == us) and abs(x.own - v) < 2e-5 and abs(x.doubt - e) < 2e-5
            assert x.moves[:6] == [enc.move_to_index(m, b.turn) for m in six] and np.allclose(x.logs[:6], lp[:len(six)], atol=1e-2)
            if six:
                ids = enc.legal_move_indices(b)
                every = made_up(enc.encode_board(b)[None], [ids], True)[4][0][:len(ids)]
                assert x.moves == np.asarray(ids)[np.argsort(-every, kind="stable")[:9]].tolist()
            assert all(boards[*path, m] is y for m, y in x.next.items()) and set(x.next) <= set(x.moves[:6])
            seen += len(x.next)
    assert seen > 400


def strong(tokens, ids, whole=False):
    """For this network a side is much better off as soon as one of its men stands in the middle of the board; its chances for the moves know nothing of it."""
    v, *rest = made_up(tokens, ids, whole)
    b = [enc.decode_board(t) for t in tokens]
    middle = [sum((1 if x.turn == p.color else -1) for s in (chess.D4, chess.E4, chess.D5, chess.E5) if (p := x.piece_at(s))) for x in b]
    return [0.5 + 0.04 * (v - 0.5) + 0.1 * np.array(middle), *rest]


def test_moves_that_are_strong_everywhere_are_heard(record, monkeypatch, capsys):                   # noqa: F811
    folder, d = record
    got = {}
    for name, network in (("anything", made_up), ("middle", strong)):
        run(monkeypatch, folder, network, "think", "--record", folder / "eight", "--think", folder / "rule.json", "--price", 0.01, "--rounds", 20, "--run", name)
        sets = []
        for _, group, boards in ec.trees(folder / name, folder / "rule.json"):
            echo = ec.echoes(boards)
            for path, b in boards.items():
                if len(b.moves) >= 6 and all(m in b.next for m in b.moves[:6]):
                    w = b.worth()
                    best = max(b.moves[:6], key=w.get)
                    sets.append((group, b.ours, [(m == best, lp, ec.features(ec.heard(echo, b.ours, m, path))) for m, lp in zip(b.moves[:6], b.logs)]))
        got[name] = ec.about_six(sets)["both sides"]
    assert got["middle"][1] > 0.02 and got["middle"][0] > 5 * abs(got["anything"][0]) and got["anything"][1] < 0.01


def test_from_end_to_end(record, monkeypatch, capsys):                                              # noqa: F811
    folder, d = record
    monkeypatch.setattr(rw, "looker", lambda a: made_up)
    monkeypatch.setattr(paths, "RUNS", folder)
    monkeypatch.setattr(sys, "argv", ["check_mistakes.py", "--record", str(folder / "eight"), "--labels", str(folder / "labels"), "--judge", "made up", "--think", str(folder / "rule.json"), "--run", "wrong",
                                      "--nodes", "3000", "--workers", "2", "--n", "18", "--least", "0.01", "--deep", "6"])
    cm.main()
    capsys.readouterr()
    known = [x for x in json.loads((folder / "wrong/mistakes.json").read_text())["mistakes"] if "missing" in x]
    args = ["--record", folder / "eight", "--think", folder / "rule.json", "--mistakes", folder / "wrong", "--run", "some"]
    run(monkeypatch, folder, made_up, "think", *args, "--rounds", 5, "--wide", 40)
    assert sorted(i for i, *_ in ec.trees(folder / "some", folder / "rule.json")) == sorted({x["index"] for x in known})
    capsys.readouterr()
    run(monkeypatch, folder, made_up, "read", *args)
    said = capsys.readouterr().out
    assert sum(int(s.split()[0]) for s in said.splitlines() if "missing moves, " in s) == len(known) and "2. which of six" in said


def test_mistakes_come_first(record, monkeypatch):                                                  # noqa: F811
    folder, d = record
    (folder / "two").mkdir()
    tried = np.flatnonzero(d["group"] % 5 < 3)
    (folder / "two/mistakes.json").write_text(json.dumps({"mistakes": [{"index": int(tried[7]), "missing": "e2e4"}, {"index": int(tried[3]), "missing": "e2e4"}, {"index": int(tried[5])}]}))
    args = ["think", "--record", folder / "eight", "--think", folder / "rule.json", "--mistakes", folder / "two", "--rounds", 1, "--block", 2]
    run(monkeypatch, folder, made_up, *args, "--run", "only")
    run(monkeypatch, folder, made_up, *args, "--run", "more", "--also", 4)
    got = {k: [int(i) for f in sorted((folder / k).glob("echo_*.npz")) for i in np.load(f)["index"]] for k in ("only", "more")}
    assert got["only"] == got["more"][:2] == [tried[3], tried[7]] and len(set(got["more"])) == 6 and set(got["more"]) <= set(tried)
