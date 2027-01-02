import random

import chess
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.arena import Game, play_match


def _python_chess_result(start, moves, color):
    """The same ending rules, from python-chess with its full history."""
    b = chess.Board(start)
    for i, u in enumerate(moves):
        b.push(chess.Move.from_uci(u))
        o = b.outcome(claim_draw=False)
        if o and o.termination == chess.Termination.CHECKMATE:
            end = (1.0 if o.winner == color else 0.0, "checkmate")
        elif o and o.termination == chess.Termination.STALEMATE:
            end = (0.5, "stalemate")
        elif b.is_repetition(3):
            end = (0.5, "repetition")
        elif b.halfmove_clock >= 100:
            end = (0.5, "fifty moves")
        elif b.is_insufficient_material():
            end = (0.5, "insufficient material")
        else:
            continue
        return i + 1, end
    return None


def test_game_endings_match_python_chess():
    rng, reasons = random.Random(0), set()
    starts = [chess.STARTING_FEN, "8/8/4k3/8/8/3QK3/8/8 w - - 0 1", "8/8/4k3/8/8/3NK3/7p/8 b - - 0 1",
              "7k/5K2/8/6Q1/8/8/8/8 w - - 0 1", "4k3/8/8/8/8/8/8/R3K2R w KQ - 90 1"]
    for n in range(150):
        g = Game({"fen": starts[n % len(starts)], "white": n % 2 == 0, "nodes": 1}, max_plies=2000)
        while g.over is None:
            g.push(rng.choice(list(g.board.legal_moves)))
        assert _python_chess_result(g.start, g.moves, g.color) == (len(g.moves), g.over)
        reasons.add(g.over[1])
    assert {"checkmate", "stalemate", "repetition", "fifty moves", "insufficient material"} <= reasons


def test_a_match_plays_every_game_legally_and_once():
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    fens = ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -", "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
            "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - -"]
    specs = [{"opening": i, "fen": f, "white": w, "nodes": 20} for i, f in enumerate(fens) for w in (True, False)] * 2
    rng = np.random.default_rng(0)

    def pick(tokens, legal):           # a random legal mover
        return np.array([rng.choice(row[row >= 0]) if (row >= 0).any() else 0 for row in legal], np.int16)
    games = []
    st = play_match(pick, specs, sf, workers=2, group=3, max_groups=4, sink=games.append)
    assert st["games"] == len(specs) == len(games)
    key = lambda g: (g["opening"], g["white"])  # noqa: E731
    assert sorted(map(key, games)) == sorted(map(key, specs))
    for g in games:
        b = enc.board_from_fen(g["fen"])
        for u in g["moves"].split():
            m = chess.Move.from_uci(u)
            assert m in b.legal_moves
            b.push(m)
        assert g["plies"] == len(b.move_stack)
        if g["reason"] == "checkmate":
            assert b.is_checkmate() and g["score"] == float((not b.turn) == (chess.WHITE if g["white"] else chess.BLACK))


def test_lockstep_plays_the_same_games_one_side_at_a_time():
    """Two players that always answer the same: in lockstep not one game changes, every call is about one player's positions only, and fewer places are empty."""
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    fens = ["rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - -", "8/8/4k3/8/8/8/2p2K2/8 b - -"]
    specs = [{"opening": i, "fen": fens[i % 4], "white": w, "nodes": 0, "uid": 2 * i + (not w)} for i in range(18) for w in (True, False)]
    got = {}
    for lockstep in (False, True):
        calls, games = [], []

        def pick(tokens, legal, uid):
            live = legal[:, 0] >= 0
            assert np.array_equal(live, uid >= 0)
            player = ((tokens[:, 67] & 1) != (uid & 1)).astype(int)
            calls.append((len(uid), live.sum(), set(player[live])))
            n = np.maximum((legal >= 0).sum(1), 1)
            return legal[np.arange(len(uid)), (tokens.astype(np.int64) @ np.arange(1, 69) + 7919 * uid + 31 * player) % n]
        pick.by_game = True
        st = play_match(pick, specs, sf, workers=2, group=3, max_groups=4, max_plies=60, sink=games.append, rep=True, fixed=True, lockstep=lockstep)
        assert st["games"] == len(specs) == len({g["uid"] for g in games})
        assert st["positions"] == sum(g["plies"] for g in games) and st["batches"] == len(calls)
        got[lockstep] = {g["uid"]: (g["moves"], g["score"], g["reason"]) for g in games}, st["positions"] / sum(c[0] for c in calls), calls
    assert got[True][0] == got[False][0] and len({g[0] for g in got[True][0].values()}) > 30
    assert all(len(c[2]) <= 1 and c[0] == 6 for c in got[True][2]) and max(len(c[2]) for c in got[False][2]) == 2
    assert got[True][1] > got[False][1]


def test_lockstep_against_stockfish_asks_about_every_game():
    """There is only one player then, and nobody waits."""
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    specs = [{"opening": 0, "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -", "white": w, "nodes": 20} for w in (True, False)] * 4
    games, calls = [], []

    def pick(tokens, legal):
        calls.append((legal[:, 0] >= 0).sum())
        return np.where(legal[:, 0] >= 0, legal[:, 0], 0)
    st = play_match(pick, specs, sf, workers=2, group=2, max_plies=30, sink=games.append, lockstep=True)
    assert st["games"] == len(specs) == len(games) and calls[0] == 4
    assert sum(calls) == st["positions"] == sum((g["plies"] + g["white"]) // 2 for g in games)


def test_exact_asks_about_no_empty_place():
    """On a slow machine every position costs time: with exact and groups of one, just the moves of the games are computed."""
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -"
    specs = [{"opening": i, "fen": fen, "white": True, "nodes": 0, "uid": 2 * i} for i in range(7)]
    rng, asked, games = np.random.default_rng(0), [], []

    def pick(tokens, legal):
        assert (legal[:, 0] >= 0).all()
        asked.append(len(legal))
        return np.array([rng.choice(row[row >= 0]) for row in legal], np.int16)
    st = play_match(pick, specs, sf, workers=2, group=1, max_groups=3, max_plies=30, sink=games.append, exact=True)
    assert len(games) == 7 and set(asked) <= {1, 2, 3}
    assert sum(asked) == st["positions"] == sum(g["plies"] for g in games)


def test_a_duel_gives_each_model_its_own_side():
    from chessr.arena import duel_picker
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")

    def mover(which):              # first or last legal move in the list: tells the two apart
        def pick(tokens, legal):
            assert tokens[:, 67].max() <= 1                  # neither asked for repetitions
            n = (legal >= 0).sum(1)
            return legal[np.arange(len(legal)), 0 if which == "first" else np.maximum(n - 1, 0)]
        pick.rep = False
        return pick
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -"
    specs = [{"opening": i, "fen": fen, "white": w, "nodes": 0, "uid": 2 * i + (not w)} for i in range(3) for w in (True, False)]
    games = []
    play_match(duel_picker(mover("first"), mover("last")), specs, sf, workers=1, group=3, max_plies=12, sink=games.append)
    assert len(games) == 6
    for g in games:
        b = enc.board_from_fen(g["fen"])
        for u in g["moves"].split():
            ids = enc.legal_move_indices(b)
            first_to_move = (b.turn == chess.WHITE) == g["white"]
            assert enc.index_to_move(int(ids[0 if first_to_move else -1]), b.turn).uci() == u
            b.push_uci(u)


@pytest.mark.parametrize("ending", ["crash", "finish"])
def test_the_program_exits_with_games_still_queued(tmp_path, ending):
    """It once did not: Python waits at exit for queued games nobody will play. On a rented GPU
    that cost about $9 before it was noticed."""
    import subprocess
    import sys
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    script = tmp_path / "run.py"
    script.write_text(f"""
import sys
sys.path.insert(0, {str(paths.ROOT)!r})
import chess
from chessr.arena import Arena
if __name__ == "__main__":
    a = Arena(lambda: {{"fen": chess.STARTING_FEN, "white": True, "nodes": 0, "pad": "x" * 400}}, {sf!r}, 1, group=512, max_plies=2)
    try:
        a.run(lambda t, l: (l[:, 0],), 10)
        if {ending == "crash"}:
            raise ValueError("boom")
    finally:
        a.close()
    print("end")
""")
    p = subprocess.run([sys.executable, str(script)], timeout=60, capture_output=True, text=True)
    assert (p.returncode, "boom" in p.stderr) == ((1, True) if ending == "crash" else (0, False)), p.stderr
