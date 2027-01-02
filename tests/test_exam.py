"""scripts/exam.py: whose chance is it, what happens where the game is over, and does the second number help where it should?"""
import json
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exam  # noqa: E402
from review_numbers import Test as Judged  # noqa: E402

# a program that speaks UCI and knows only this: Black to move has 0.1 wins and 0.3 draws of 1, White to move 0.6 and 0.3. It wants to be told its weights
PROGRAM = '''
import sys
black, loaded = False, False
for line in sys.stdin:
    w = line.split()
    if not w: continue
    if w[0] == "uci": print("id name fake\\noption name WeightsFile type string default <none>\\noption name UCI_ShowWDL type check default false\\nuciok", flush=True)
    elif w[0] == "isready": print("readyok", flush=True)
    elif w[0] == "setoption" and "WeightsFile" in w: loaded = w[-1] == "here.pb"
    elif w[0] == "position":
        n = len(w) - w.index("moves") - 1 if "moves" in w else 0
        start = "b" if "fen" in w and w[w.index("fen") + 2] == "b" else "w"
        black = (start == "b") != (n % 2 == 1)
    elif w[0] == "go":
        assert loaded and w[w.index("nodes") + 1] == "1"
        print("info depth 1 nodes 1 score cp 0 wdl " + ("100 300 600" if black else "600 300 100") + "\\nbestmove (none)", flush=True)
    elif w[0] == "quit": break
'''


@pytest.fixture
def positions(tmp_path):
    fools = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq -"                      # the queen mates on h4
    rows = [{"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "moves": [], "candidates": ["e2e4", "d2d4", "g1f3"]},
            {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "moves": ["e2e4"], "candidates": ["e7e5", "c7c5"]},
            {"fen": fools, "moves": [], "candidates": ["d8h4", "b8c6"]}]
    (tmp_path / "positions.json").write_text(json.dumps({"fresh": rows}))
    (tmp_path / "fake.py").write_text(PROGRAM)
    return tmp_path


def test_another_program_takes_it(positions, monkeypatch):
    run = [sys.executable, str(positions / "fake.py")]
    popen = chess.engine.SimpleEngine.popen_uci if hasattr(chess, "engine") else __import__("chess.engine").engine.SimpleEngine.popen_uci
    monkeypatch.setattr("chess.engine.SimpleEngine.popen_uci", lambda command, **more: popen(run, **more))
    exam.main(["--positions", str(positions / "positions.json"), "take", "--engine", "fake", "--name", "it", "--option", "WeightsFile=here.pb", "--processes", "2", "--out", str(positions)])
    z = np.load(positions / "exam_it.npz")
    # White has moved, Black is to move and has 0.1 + 0.15: White gets 0.75. After Black's moves White has 0.6 + 0.15: Black gets 0.25
    assert np.allclose(z["value"][0, :3], 0.75) and np.isnan(z["value"][0, 3]) and np.allclose(z["value"][1, :2], 0.25)
    assert z["value"][2, 0] == 1 and np.isnan(z["second"][2, 0]) and np.allclose(z["value"][2, 1], 0.25)                                # mate: nobody is asked
    assert np.allclose(z["second"][0, :3], 0.3)
    with pytest.raises(AssertionError, match="does not know"):
        exam.ask("fake", {"Backend": "blas"}, 1, [], 1e12)


def test_the_second_number_counts_only_where_it_says_something():
    rng = np.random.default_rng(1)
    said, second = rng.uniform(0.05, 0.95, (2000, 4)), rng.uniform(0, 1, (2000, 4))
    for share, better in ((0.3, True), (0.0, False)):
        truth = np.clip(said ** 1.3 + share * (second - 0.5) * said * (1 - said) * 4 + 0.03 * rng.standard_normal(said.shape), 0, 1)
        T = Judged(truth)
        one, both = T.between(exam.bend(T, said))[0], T.between(exam.bend(T, said, second))[0]
        noise = 0.03 * 0.75 ** 0.5                                         # what is right or wrong about all four moves together is taken out
        assert abs(both / noise - 1) < 0.03 and (one > 1.6 * noise if better else abs(one / noise - 1) < 0.03)


def test_boards_that_are_over(positions):
    rows = exam.boards(positions / "positions.json")
    assert [(i, j) for i, j, _ in rows] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1)]
    assert [exam.over(b) for _, _, b in rows] == [None] * 5 + [1.0, None]
    stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert exam.over(stale) == 0.5
