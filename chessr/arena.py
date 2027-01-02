"""Fast matches: one GPU process plays hundreds of games at once against Stockfish at fixed nodes.

Worker processes own the games. Each has its own single-threaded Stockfish and two groups of
games: while one group waits for the model, the worker plays Stockfish's moves in the other.
Positions travel through shared memory; the main process stacks whatever groups are waiting into
one batch, so the GPU sees large batches and each game still gets its moves in order.

Games end only by the rules (checkmate, stalemate, threefold repetition, 50 moves, insufficient
material), or as a draw after `max_plies`. Nothing adjudicates. Stockfish gets the whole move list,
so it sees repetitions. Its hash is shared by a worker's games, not cleared between them.

play_match plays a fixed list of games. Arena keeps going: games are added as others finish, the
model may change in between, and nodes = 0 means self-play (the model makes every move, and the
score is White's). It is the game generator for learning from wins (chessr/rl.py).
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
    """One game, with its own repetition count. `over` is None or (model's score, reason); in
    self-play (nodes 0) the score is White's."""

    def __init__(self, spec: dict, max_plies: int = 600):
        self.spec, self.max_plies = spec, max_plies
        self.board = enc.board_from_fen(spec["fen"])
        self.start = self.board.fen()
        self.color = chess.WHITE if spec["white"] else chess.BLACK     # the model's colour
        self.selfplay = spec["nodes"] == 0
        if self.selfplay:
            self.color = chess.WHITE
        self.moves: list[str] = []
        self.seen = Counter([self.board._transposition_key()])
        self.over = None

    def models_turn(self) -> bool:
        return self.selfplay or self.board.turn == self.color

    def repeated(self) -> bool:
        return self.seen[self.board._transposition_key()] >= 2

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


def _abandon(queues):
    """Let the program exit with messages unread: by default Python waits at exit until someone
    has taken them, which is for ever once the workers are gone."""
    for q in queues:
        q.close()
        q.cancel_join_thread()


def _arrays(shm, n_groups: int, g: int):
    """tokens (n_groups, g, 68) uint8, legal ids (n_groups, g, 218) int16 with -1 padding, picks int16,
    and the number of the game in each slot (spec "uid"), int32, -1 where no move is asked for."""
    n = n_groups * g
    return (np.ndarray((n_groups, g), np.int32, shm.buf, 0),
            np.ndarray((n_groups, g, MAX_LEGAL), np.int16, shm.buf, 4 * n),
            np.ndarray((n_groups, g), np.int16, shm.buf, 4 * n + 2 * n * MAX_LEGAL),
            np.ndarray((n_groups, g, enc.N_TOKENS), np.uint8, shm.buf, 6 * n + 2 * n * MAX_LEGAL))


def shm_bytes(n_groups: int, g: int) -> int:
    return n_groups * g * (enc.N_TOKENS + 2 * MAX_LEGAL + 6)


def _worker(wid: int, shm_name: str, n_groups: int, g: int, sf_path: str, jobs, ask, answer, out, max_plies: int,
            rep: bool = False, lockstep: bool = False):
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        uid, legal, picks, tokens = _arrays(shm, n_groups, g)
        sf = Uci(sf_path)
        groups = {wid: [None] * g} if lockstep else {2 * wid: [None] * g, 2 * wid + 1: [None] * g}
        side = dict.fromkeys(groups, 0)     # lockstep: whose moves are asked for in this step, the first player's (0) or the second's (1)

        def asked(game, gid) -> bool:
            """In lockstep a game between two players waits for a step that is its mover's. That happens once at most, before its first move."""
            return not lockstep or not game.selfplay or ((game.board.turn == chess.BLACK) != bool(game.spec["uid"] & 1)) == side[gid]

        def sf_turn(game):
            if game.over is None and not game.models_turn():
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
                legal[gid, i], uid[gid, i] = -1, -1
                live |= slots[i] is not None
                if slots[i] is not None and asked(slots[i], gid):
                    b = slots[i].board
                    ids = enc.legal_move_indices(b)
                    tokens[gid, i] = enc.encode_board(b, rep and slots[i].repeated())
                    uid[gid, i] = slots[i].spec.get("uid", -1)
                    legal[gid, i, :len(ids)] = ids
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
                if game is not None and legal[gid, i, 0] >= 0:
                    game.push(enc.index_to_move(int(picks[gid, i]), game.board.turn))
                    sf_turn(game)
            side[gid] ^= 1
            if refill(gid):
                ask.put(gid)
                waiting += 1
        sf.close()
        ask.put(None)
    except Exception:
        out.put({"error": traceback.format_exc()})
        ask.put(None)


def play_match(pick, specs: list[dict], sf_path: str, workers: int, group: int = 128, max_groups: int = 8,
               max_plies: int = 600, report=None, sink=None, rep: bool = False, fixed: bool = False, exact: bool = False, lockstep: bool = False) -> dict:
    """Play every spec {"id", "fen", "white", "nodes"}. pick(tokens (n, 68), legal ids (n, 218)) ->
    move ids; it is called with n = group * (1, 2, 4 or ... max_groups); fixed: always max_groups, so that
    nothing is compiled twice; exact: just as many as there are, for slow machines (group = 1: not one position too many). sink(result) per game.
    lockstep, for a player that takes seconds for a batch: workers * group games at once, half as many as otherwise, and every call is about all of them (max_groups does not count); in a match of two players
    (nodes 0, an even "uid": the first has White) about those of one player, who has the move in all of them. So his batch is full, and there are fewer games to wait for at the end."""
    ctx = mp.get_context("spawn")
    per = 1 if lockstep else 2                                   # groups of a worker
    group = max(1, min(group, -(-len(specs) // (per * workers))))
    n_groups = per * workers
    if lockstep:
        max_groups = workers
    shm = shared_memory.SharedMemory(create=True, size=shm_bytes(n_groups, group))
    jobs, ask, out = ctx.Queue(), ctx.Queue(), ctx.Queue()
    answers = [ctx.Queue() for _ in range(workers)]
    procs = []
    stats = {"games": 0, "positions": 0, "batches": 0, "model_s": 0.0}
    t0 = last = time.time()
    try:
        uid, legal, picks, tokens = _arrays(shm, n_groups, group)
        for s in specs:
            jobs.put(s)
        jobs.put(None)
        procs = [ctx.Process(target=_worker, daemon=True, args=(
            w, shm.name, n_groups, group, sf_path, jobs, ask, answers[w], out, max_plies, rep, lockstep)) for w in range(workers)]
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

        running, took, until = workers, 0.0, 0.0
        while running:
            gids = []
            block = True
            while len(gids) < (running if lockstep else max_groups):
                try:
                    x = ask.get(timeout=120) if block or lockstep else ask.get(timeout=max(0.001, until - time.time())) if fixed else ask.get(block=False)
                except Exception:           # queue.Empty
                    alive = sum(p.is_alive() for p in procs)
                    if alive < running if lockstep else block and not alive:
                        raise RuntimeError("a worker stopped" if lockstep else "all workers stopped")
                    if lockstep:
                        continue            # somebody takes long
                    break
                if x is None:
                    running -= 1
                    if not running:
                        break
                    continue
                gids.append(x)
                if block:                   # fixed: a half-empty batch costs as much as a full one, so wait a moment for the others
                    until = time.time() + 0.3 * took
                block = False
            if gids:
                size = max_groups if fixed else len(gids) if exact else 1
                while size < len(gids):
                    size *= 2
                idx = gids + [gids[0]] * (size - len(gids))     # few batch shapes, so few compilations
                t1 = time.time()
                args = (tokens[idx].reshape(-1, enc.N_TOKENS), legal[idx].reshape(-1, MAX_LEGAL))
                mv = np.asarray(pick(*args, uid[idx].reshape(-1)) if getattr(pick, "by_game", False) else pick(*args))
                took = min(time.time() - t1, 10.0)
                stats["model_s"] += took
                mv = mv.reshape(size, group)
                for j, gid in enumerate(gids):
                    stats["positions"] += int((legal[gid, :, 0] >= 0).sum())
                    picks[gid] = mv[j]
                    answers[gid // per].put(gid)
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
        _abandon([jobs, ask, out, *answers])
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
    f.rep = player.rep
    return f


def duel_picker(a, b):
    """Two models against each other, in games with nodes = 0: a has White in games with an even
    uid. Both models look at every position and the one to move is listened to."""
    def pick(tokens, legal, uid):
        a_moves = (tokens[:, 67] & 1) == (uid & 1)
        plain = tokens.copy()
        plain[:, 67] &= 1                      # for a model without repetition input
        x, y = a(tokens if a.rep else plain, legal), b(tokens if b.rep else plain, legal)
        return np.where(a_moves, np.asarray(x), np.asarray(y))
    pick.by_game, pick.rep = True, a.rep or b.rep
    return pick


class Arena:
    """Games without end. next_spec() supplies {"fen", "white", "nodes"} whenever a game finishes;
    run(pick, n) plays until n more games are done and leaves the rest standing for the next run.

    pick(tokens, legal ids) -> (move ids, extra arrays...). Each position the model moved in is
    passed to on_batch(uid, tokens, legal, *pick's outputs), without empty slots, in the order of
    play within a game; each finished game to on_game(result)."""

    def __init__(self, next_spec, sf_path: str, workers: int, group: int = 64, max_groups: int = 8,
                 max_plies: int = 600, rep: bool = False, fixed: bool = False):
        ctx = mp.get_context("spawn")
        self.next_spec, self.group, self.max_groups, self.workers, self.fixed = next_spec, group, max_groups, workers, fixed
        n_groups = 2 * workers
        self.shm = shared_memory.SharedMemory(create=True, size=shm_bytes(n_groups, group))
        self.uid, self.legal, self.picks, self.tokens = _arrays(self.shm, n_groups, group)
        self.jobs, self.ask, self.out = ctx.Queue(), ctx.Queue(), ctx.Queue()
        self.answers = [ctx.Queue() for _ in range(workers)]
        self.n_jobs, self.waiting, self.slots, self.took = 0, [], n_groups * group, 0.0
        for _ in range(2 * self.slots):       # twice the slots, so a worker never waits for a game
            self._feed()
        self.procs = [ctx.Process(target=_worker, daemon=True, args=(
            w, self.shm.name, n_groups, group, sf_path, self.jobs, self.ask, self.answers[w], self.out, max_plies,
            rep)) for w in range(workers)]
        for p in self.procs:
            p.start()

    def _feed(self):
        self.jobs.put({**self.next_spec(), "uid": self.n_jobs})
        self.n_jobs += 1

    def _drain(self, on_game) -> int:
        n = 0
        while not self.out.empty():
            r = self.out.get()
            if "error" in r:
                raise RuntimeError("worker failed:\n" + r["error"])
            self._feed()
            on_game(r)
            n += 1
        return n

    def run(self, pick, n_games: int, on_batch=lambda *a: None, on_game=lambda r: None) -> dict:
        t0, done, positions = time.time(), 0, 0
        while done < n_games:
            deadline = time.time() + 120
            while not self.waiting:
                done += self._drain(on_game)
                try:
                    self.waiting.append(self.ask.get(timeout=0.5))
                except Exception:               # queue.Empty
                    if time.time() > deadline or not all(p.is_alive() for p in self.procs):
                        self._drain(on_game)    # raises the worker's own error if there is one
                        raise RuntimeError("the game workers stopped answering")
            until = time.time() + (0.3 * self.took if self.fixed else 0)
            while len(self.waiting) < self.max_groups and (not self.ask.empty() or time.time() < until):
                try:
                    self.waiting.append(self.ask.get(timeout=max(0.001, until - time.time())))
                except Exception:               # queue.Empty
                    break
            if None in self.waiting:
                self._drain(on_game)
                raise RuntimeError("a game worker stopped")
            gids, self.waiting = self.waiting, []
            size = self.max_groups if self.fixed else 1                   # fixed: one batch size, compiled once
            while size < len(gids):
                size *= 2
            idx = gids + [gids[0]] * (size - len(gids))
            tokens, legal = self.tokens[idx].reshape(-1, enc.N_TOKENS), self.legal[idx].reshape(-1, MAX_LEGAL)
            n = len(gids) * self.group
            by_game = getattr(pick, "by_game", False)       # also wants the games' numbers, -1 in the padding
            ids = (np.where(np.arange(len(tokens)) < n, self.uid[idx].reshape(-1), -1),) if by_game else ()
            t1 = time.time()
            res = [np.asarray(a) for a in pick(tokens, legal, *ids)]
            self.took = min(time.time() - t1, 10.0)
            live = np.flatnonzero(legal[:n, 0] >= 0)
            on_batch(self.uid[gids].reshape(-1)[live], tokens[live], legal[live], *[a[live] for a in res])
            positions += len(live)
            for j, gid in enumerate(gids):
                self.picks[gid] = res[0][j * self.group:(j + 1) * self.group]
                self.answers[gid // 2].put(gid)
            done += self._drain(on_game)
        return {"games": done, "positions": positions, "seconds": time.time() - t0}

    def close(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            p.join(timeout=5)
        _abandon([self.jobs, self.ask, self.out, *self.answers])
        self.shm.close()
        self.shm.unlink()
