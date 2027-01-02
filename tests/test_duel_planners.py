"""The match program from end to end: real games and a real Stockfish, with a stand-in for the network. A few seconds, no dream."""
import gzip
import json
import sys
from collections import Counter
from types import SimpleNamespace

import chess
import numpy as np
import pytest

from chessr import dreamlearn, encoding as enc, paths, planlearn
from test_arena import _python_chess_result

KNIGHT = [enc.move_to_index(chess.Move.from_uci(u), chess.WHITE) for u in ("f3g1", "g1f3")]        # the same numbers for both colours


def _hash(b):
    e = enc.encode_board(b)
    return dreamlearn.board_hash(np.r_[e[:66], e[67] & 1][None])[0]


class StandIn:
    """Moves a knight to and fro, says what a PlanLearner says, and keeps lists of the dreams that were made and of whose judge was asked."""
    asked, made = [], []

    def __init__(self, base, imagination, arms, precision, **more):
        self.made.append((list(arms), more["valuer"], more.get("lead"), more["replies"], more["answers"], type(more["think"][0]).__module__ if more.get("think") else False, *([more["recall"]] if more.get("recall") else [])))
        self.m = SimpleNamespace(n_dev=1, fz={"valuer": more["valuer"]}, other=lambda judge, lead: {"valuer": judge})
        self.start = {n: np.zeros((0, 256), np.float32) for n in arms}

    def act(self, tokens, legal, twice, notes, arm, greedy=False, fz=None):
        assert greedy
        self.asked.append((fz or self.m.fz)["valuer"])
        move, after = np.zeros(len(tokens), np.int16), np.zeros((len(tokens), 2), np.uint32)
        for i, (t, l) in enumerate(zip(tokens, legal)):
            if l[0] >= 0:
                move[i] = next((k for k in KNIGHT if k in l), l[0])
                b = enc.decode_board(t)
                b.push(enc.index_to_move(int(move[i]), b.turn))
                after[i] = _hash(b)
        return move, None, None, None, notes, None, after, None


@pytest.mark.parametrize("levels", [[], ["200", "2000"]])
@pytest.mark.parametrize("own_judge", ["narrow", "wide", None, "thinks", "both think", "second thoughts", "in step", "remembers"])
def test_a_match_from_end_to_end(tmp_path, monkeypatch, levels, own_judge):
    try:
        paths.stockfish_path()
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    sys.path.insert(0, str(paths.ROOT / "scripts"))
    import duel_planners
    thinks, seen, today = own_judge in ("thinks", "both think", "second thoughts", "in step", "remembers"), {}, tmp_path / "today.npz"
    new = today if thinks else tmp_path / "new.npz"
    np.savez(today, a0=0), np.savez(new, r0=0, **({"wide": 1} if own_judge == "wide" else {}))

    class Memory(dreamlearn.Memory):
        def forget(self, uid):
            seen[uid] = dict(self.count[uid])
            super().forget(uid)
    monkeypatch.setattr(dreamlearn, "Memory", Memory), monkeypatch.setattr(planlearn, "PlanLearner", StandIn)
    monkeypatch.setattr(paths, "MATCHES", tmp_path), monkeypatch.setattr(StandIn, "asked", []), monkeypatch.setattr(StandIn, "made", [])
    (tmp_path / "book.epd").write_text("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -\nrnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -\n")
    monkeypatch.setattr(sys, "argv", ["duel_planners.py", "--name", "m", "--new", "none=x", "--old", "none=x", "--dream", "3,3", "--same-dream", "--valuer", str(today),
                                      "--openings", str(tmp_path / "book.epd"), "--workers", "1", "--group", "2", "--max-groups", "2", "--fixed",
                                      *(["--think", str(paths.ROOT / ("configs/second.json" if own_judge in ("second thoughts", "in step") else "configs/think.json"))] if thinks else []),
                                      *{"both think": ["--old-thinks"], "second thoughts": ["--old-think", str(paths.ROOT / "configs/think.json")],
                                        "in step": ["--old-think", str(paths.ROOT / "configs/think.json"), "--lockstep"], "remembers": ["--old-thinks", "--recall", "short.npz"]}.get(own_judge, []),
                                      *(["--old-leads", "--new-judge", str(new)] if own_judge else []), *(["--sf-nodes", *levels] if levels else [])])
    duel_planners.main()

    games = [json.loads(line) for line in gzip.open(tmp_path / f"m/new_vs_{'stockfish' if levels else 'old'}.jsonl.gz", "rt")]
    assert sorted((g["opening"], g["white"], g["nodes"]) for g in games) == sorted((i, w, int(n)) for i in (0, 1) for w in (True, False) for n in levels or [0])
    assert len({g["uid"] for g in games}) == len(games) == len(seen)
    for g in games:
        moves = g["moves"].split()                                    # the score is the new player's, whatever its colour
        assert _python_chess_result(enc.board_from_fen(g["fen"]).fen(), moves, chess.WHITE if g["white"] else chess.BLACK) == (len(moves), (g["score"], g["reason"]))
        b, boards, turns = enc.board_from_fen(g["fen"]), [], []
        for i, u in enumerate(moves):
            boards.append(tuple(map(int, _hash(b))))
            if not levels or (b.turn == chess.WHITE) == g["white"]:
                turns.append(i)
            b.push_uci(u)
        assert seen[g["uid"]] == Counter(boards[turns[0]:turns[-1] + 1])        # it remembers every board, those after its own moves too
    assert set(StandIn.asked) == ({str(new)} if levels and own_judge else {str(today), str(new)} if own_judge else {str(today)})
    assert StandIn.made == {"narrow": [(["new", "old"], str(today), True, 3, 3, False)], None: [(["new", "old"], str(today), None, 3, 3, False)],
                            "wide": [(["new"], str(new), True, 3, 3, False), (["old"], str(today), True, 3, 3, False)],       # a wide judge and a narrow one: a dream for each
                            "thinks": [(["new"], str(today), True, 3, 3, "chessr.thinking"), (["old"], str(today), True, 3, 3, False)],    # or one goes on and the other does not
                            "both think": [(["new", "old"], str(today), True, 3, 3, "chessr.thinking")],
                            "second thoughts": [(["new"], str(today), True, 3, 3, "chessr.wider"), (["old"], str(today), True, 3, 3, "chessr.thinking")],
                            "remembers": [(["new"], str(today), True, 3, 3, "chessr.thinking", "short.npz"), (["old"], str(today), True, 3, 3, "chessr.thinking")],    # only the new one
                            "in step": [(["new"], str(today), True, 3, 3, "chessr.wider"), (["old"], str(today), True, 3, 3, "chessr.thinking")]}[own_judge]      # the same games, every batch one side's
    row = json.loads((tmp_path / "m/summary.json").read_text())["players"][f"new_vs_{'stockfish' if levels else 'old'}"]
    assert list(row["rungs"]) == (levels or ["0"]) and row["n"] == len(games)
    assert np.mean([g["score"] for g in games]) == (0.0 if levels else 0.5)      # Stockfish beats a knight to and fro, and two of them draw
