"""Fast matches: one GPU process plays hundreds of games at once against Stockfish at fixed nodes.

Worker processes own the games. Each has its own single-threaded Stockfish and two groups of
games: while one group waits for the model, the worker plays Stockfish's moves in the other.
Positions travel through shared memory; the main process stacks whatever groups are waiting into
one batch, so the GPU sees large batches and each game still gets its moves in order.

Games end only by the rules (checkmate, stalemate, threefold repetition, 50 moves, insufficient
material), or as a draw after `max_plies`. Nothing adjudicates. Stockfish gets the whole move list,
so it sees repetitions. Its hash is shared by a worker's games, not cleared between them.
"""
from __future__ import annotations

import multiprocessing as mp
import subprocess
import time
import traceback
from collections import Counter
from multiprocessing import shared_memory

import chess
import numpy as np

from . import encoding as enc

MAX_LEGAL = 218


class Uci:
    """A bare UCI pipe: much less overhead per move than python-chess's asynchronous engine."""

    def __init__(self, path: str, hash_mb: int = 16):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.say("uci")
        self.until("uciok")
        self.say(f"setoption name Threads value 1\nsetoption name Hash value {hash_mb}\nucinewgame\nisready")
        self.until("readyok")

    def say(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, word: str) -> str:
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish stopped")
            if line.startswith(word):
                return line

    def move(self, start_fen: str, moves: list[str], nodes: int) -> chess.Move:
        self.say(f"position fen {start_fen}" + (" moves " + " ".join(moves) if moves else "") + f"\ngo nodes {nodes}")
        return chess.Move.from_uci(self.until("bestmove").split()[1])

    def close(self):
        self.say("quit")
        self.p.wait(timeout=5)


class Game:
    """One game, with its own repetition count. `over` is None or (model's score, reason)."""

    def __init__(self, spec: dict, max_plies: int = 300):
        self.spec, self.max_plies = spec, max_plies
        self.board = enc.board_from_fen(spec["fen"])
        self.start = self.board.fen()
        self.color = chess.WHITE if spec["white"] else chess.BLACK     # the model's colour
        self.moves: list[str] = []
        self.seen = Counter([self.board._transposition_key()])
        self.over = None

    def push(self, mv: chess.Move):
        b = self.board
        zeroing = b.is_zeroing(mv)
        self.moves.append(mv.uci())
        b.push(mv)
        b.move_stack.clear()         # the history is in self.moves and self.seen: keep the board light
        b._stack.clear()
        if zeroing:                  # earlier positions can never come back
            self.seen.clear()
        key = b._transposition_key()
        self.seen[key] += 1
        if not any(b.generate_legal_moves()):
            if b.is_check():
                self.over = (0.0 if b.turn == self.color else 1.0, "checkmate")
            else:
                self.over = (0.5, "stalemate")
        elif self.seen[key] >= 3:
            self.over = (0.5, "repetition")
        elif b.halfmove_clock >= 100:
            self.over = (0.5, "fifty moves")
        elif b.is_insufficient_material():
            self.over = (0.5, "insufficient material")
        elif len(self.moves) >= self.max_plies:
            self.over = (0.5, "too long")

    def result(self) -> dict:
        return {**self.spec, "score": self.over[0], "reason": self.over[1], "plies": len(self.moves),
                "moves": " ".join(self.moves)}


def _arrays(shm, n_groups: int, g: int):
    """tokens (n_groups, g, 68) uint8, legal ids (n_groups, g, 218) int16 with -1 padding, picks int16."""
    a, b = n_groups * g * enc.N_TOKENS, n_groups * g * MAX_LEGAL * 2
    return (np.ndarray((n_groups, g, enc.N_TOKENS), np.uint8, shm.buf, 0),
            np.ndarray((n_groups, g, MAX_LEGAL), np.int16, shm.buf, a),
            np.ndarray((n_groups, g), np.int16, shm.buf, a + b))


def shm_bytes(n_groups: int, g: int) -> int:
    return n_groups * g * (enc.N_TOKENS + 2 * MAX_LEGAL + 2)


def _worker(wid: int, shm_name: str, n_groups: int, g: int, sf_path: str, jobs, ask, answer, out, max_plies: int):
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        tokens, legal, picks = _arrays(shm, n_groups, g)
        sf = Uci(sf_path)
        groups = {2 * wid: [None] * g, 2 * wid + 1: [None] * g}

        def sf_turn(game):
            if game.over is None and game.board.turn != game.color:
                game.push(sf.move(game.start, game.moves, game.spec["nodes"]))

        def refill(gid) -> bool:
            """Finished games out, new ones in; writes every position the model must move in."""
            slots, live = groups[gid], False
            for i in range(g):
                while slots[i] is None or slots[i].over is not None:
                    if slots[i] is not None:
                        out.put(slots[i].result())
                        slots[i] = None
                    spec = jobs.get()
                    if spec is None:
                        jobs.put(None)      # leave the end marker for the others
                        break
                    slots[i] = Game(spec, max_plies)
                    sf_turn(slots[i])
                legal[gid, i] = -1
                if slots[i] is not None:
                    b = slots[i].board
                    ids = enc.legal_move_indices(b)
                    tokens[gid, i] = enc.encode_board(b)
                    legal[gid, i, :len(ids)] = ids
                    live = True
            return live

        waiting = 0
        for gid in groups:
            if refill(gid):
                ask.put(gid)
                waiting += 1
        while waiting:
            gid = answer.get()
            waiting -= 1
            for i, game in enumerate(groups[gid]):
                if game is not None:
                    game.push(enc.index_to_move(int(picks[gid, i]), game.board.turn))
                    sf_turn(game)
            if refill(gid):
                ask.put(gid)
                waiting += 1
        sf.close()
        ask.put(None)
    except Exception:
        out.put({"error": traceback.format_exc()})
        ask.put(None)


def play_match(pick, specs: list[dict], sf_path: str, workers: int, group: int = 128, max_groups: int = 8,
               max_plies: int = 300, report=None, sink=None) -> dict:
    """Play every spec {"id", "fen", "white", "nodes"}. pick(tokens (n, 68), legal ids (n, 218)) ->
    move ids; it is called with n = group * (1, 2, 4 or ... max_groups). sink(result) per game."""
    ctx = mp.get_context("spawn")
    group = max(1, min(group, -(-len(specs) // (2 * workers))))
    n_groups = 2 * workers
    shm = shared_memory.SharedMemory(create=True, size=shm_bytes(n_groups, group))
    jobs, ask, out = ctx.Queue(), ctx.Queue(), ctx.Queue()
    answers = [ctx.Queue() for _ in range(workers)]
    procs = []
    stats = {"games": 0, "positions": 0, "batches": 0, "model_s": 0.0}
    t0 = last = time.time()
    try:
        tokens, legal, picks = _arrays(shm, n_groups, group)
        for s in specs:
            jobs.put(s)
        jobs.put(None)
        procs = [ctx.Process(target=_worker, daemon=True, args=(
            w, shm.name, n_groups, group, sf_path, jobs, ask, answers[w], out, max_plies)) for w in range(workers)]
        for p in procs:
            p.start()

        def drain():
            while not out.empty():
                r = out.get()
                if "error" in r:
                    raise RuntimeError("worker failed:\n" + r["error"])
                stats["games"] += 1
                if sink:
                    sink(r)

        running = workers
        while running:
            gids = []
            block = True
            while len(gids) < max_groups:
                try:
                    x = ask.get(block=block, timeout=120 if block else None)
                except Exception:           # queue.Empty
                    if block and not any(p.is_alive() for p in procs):
                        raise RuntimeError("all workers stopped")
                    break
                if x is None:
                    running -= 1
                    if not running:
                        break
                    continue
                gids.append(x)
                block = False
            if gids:
                size = 1
                while size < len(gids):
                    size *= 2
                idx = gids + [gids[0]] * (size - len(gids))     # few batch shapes, so few compilations
                t1 = time.time()
                mv = np.asarray(pick(tokens[idx].reshape(-1, enc.N_TOKENS), legal[idx].reshape(-1, MAX_LEGAL)))
                stats["model_s"] += time.time() - t1
                mv = mv.reshape(size, group)
                for j, gid in enumerate(gids):
                    stats["positions"] += int((legal[gid, :, 0] >= 0).sum())
                    picks[gid] = mv[j]
                    answers[gid // 2].put(gid)
                stats["batches"] += 1
            drain()
            if report and time.time() - last > 30:
                last = time.time()
                report(stats, last - t0)
        deadline = time.time() + 30
        while stats["games"] < len(specs) and time.time() < deadline:
            drain()
            time.sleep(0.05)
        if stats["games"] != len(specs):
            raise RuntimeError(f"{stats['games']} results for {len(specs)} games")
    finally:
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        shm.close()
        shm.unlink()
    stats["seconds"] = time.time() - t0
    return stats


def model_picker(path: str, k: int | None):
    """The model's best legal move, as a compiled function of (tokens, legal ids)."""
    import jax
    import jax.numpy as jnp

    from .inference import ModelPlayer
    player = ModelPlayer(path, k=k or 1)

    @jax.jit
    def f(tokens, legal):
        n = tokens.shape[0]
        ids = legal.astype(jnp.int32)
        mask = jnp.zeros((n, enc.N_MOVES + 1), jnp.float32)
        mask = mask.at[jnp.arange(n)[:, None], jnp.where(ids >= 0, ids, enc.N_MOVES)].set(1.0)[:, :-1]
        x = {"tokens": tokens.astype(jnp.int32), "legal": mask}
        if player.looped:
            x["k"] = jnp.full((n, 1), k or 1, jnp.int32)
        return player.model(x, training=False)["policy"].argmax(-1).astype(jnp.int16)
    return f
