"""Batched PUCT tree search (AlphaZero / Leela Chess Zero style) over a policy + value model.

The budget is counted in nodes = playouts: each playout walks the tree, reaches one new
position (or a terminal one) and backs its value up, so a node budget here is directly
comparable with Stockfish's `go nodes N`. The model is called once per new position;
positions are evaluated in batches (virtual loss keeps a batch's playouts apart), which is
what makes GPU inference efficient.

    search = PUCT(model_evaluator(player))
    result = search.run(board, nodes=800)
    result.move, result.value, result.pv

Values are in [-1, 1] from the side to move's point of view (win = 1); the model's win
probability wp maps to 2 * wp - 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import chess
import numpy as np

from . import encoding as enc

# An evaluator maps boards to (legal moves, prior over those moves, value for side to move).
Evaluation = tuple[list[chess.Move], np.ndarray, float]
Evaluator = Callable[[list[chess.Board]], list[Evaluation]]


@dataclass
class SearchConfig:
    c_puct: float = 1.5           # exploration weight
    fpu_reduction: float = 0.3    # unvisited moves start at the parent's value minus this
    batch_size: int = 16          # playouts evaluated together
    prior_temp: float = 1.0       # softmax temperature on the policy logits


class Node:
    __slots__ = ("moves", "P", "N", "W", "children", "value", "terminal")

    def __init__(self):
        self.moves: list[chess.Move] | None = None   # None = not expanded yet
        self.P = self.N = self.W = None               # per legal move: prior, visits, value sum
        self.children: list[Node | None] = []
        self.value = 0.0                              # model value at this node, side to move
        self.terminal: float | None = None           # set once known: -1 mated, 0 draw

    def expand(self, moves, priors, value):
        self.moves, self.value = moves, value
        self.P = np.asarray(priors, np.float64)
        self.N = np.zeros(len(moves), np.float64)
        self.W = np.zeros(len(moves), np.float64)
        self.children = [None] * len(moves)


@dataclass
class SearchResult:
    move: chess.Move | None
    value: float                     # [-1, 1], side to move at the root
    nodes: int                       # playouts done
    evals: int                       # model evaluations done (<= nodes + 1)
    visits: dict[chess.Move, int] = field(default_factory=dict)
    pv: list[chess.Move] = field(default_factory=list)


def terminal_value(board: chess.Board) -> float | None:
    """Value for the side to move if the game is over at this node, else None.
    Inside the search a single repetition already counts as a draw (as engines do)."""
    if board.is_checkmate():
        return -1.0
    if (board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100
            or board.is_repetition(2)):
        return 0.0
    return None


class PUCT:
    def __init__(self, evaluator: Evaluator, config: SearchConfig | None = None):
        self.evaluate = evaluator
        self.cfg = config or SearchConfig()

    # ------------------------------------------------------------------ selection
    def _select(self, node: Node) -> int:
        c = self.cfg
        total = node.N.sum()
        fpu = node.value - c.fpu_reduction
        q = np.where(node.N > 0, node.W / np.maximum(node.N, 1), fpu)
        u = c.c_puct * node.P * math.sqrt(max(total, 1.0)) / (1.0 + node.N)
        return int(np.argmax(q + u))

    @staticmethod
    def _backup(path, value: float):
        """value: for the side to move at the leaf. Each edge stores values for the side
        that chose it (the parent's side to move), so the sign flips at every step."""
        for parent, i in reversed(path):
            value = -value
            parent.N[i] += 1
            parent.W[i] += value

    @staticmethod
    def _virtual_loss(path, sign: int):
        for parent, i in path:
            parent.N[i] += sign
            parent.W[i] -= sign          # count the pending playout as a loss for the chooser

    # ------------------------------------------------------------------ search
    def run(self, board: chess.Board, nodes: int) -> SearchResult:
        root = Node()
        moves, priors, value = self.evaluate([board])[0]
        if not moves:
            return SearchResult(None, terminal_value(board) or 0.0, 0, 1)
        root.expand(moves, priors, value)
        evals, done = 1, 0
        board = board.copy()             # pushed and popped along each playout
        # Batching collects several leaves before any of them is expanded. With a small budget
        # that turns the search into a one-move fan-out (every playout stops at a root child),
        # so budgets up to 64 nodes evaluate one leaf at a time.
        batch_size = 1 if nodes <= 64 else self.cfg.batch_size

        while done < nodes:
            batch: list[tuple[list, Node, chess.Board]] = []
            pending: set[int] = set()
            while len(batch) < batch_size and done + len(batch) < nodes:
                node, path = root, []
                while node.moves is not None and node.terminal is None:
                    i = self._select(node)
                    path.append((node, i))
                    board.push(node.moves[i])
                    if node.children[i] is None:
                        node.children[i] = Node()
                    node = node.children[i]
                if node.terminal is None and node.moves is None:
                    node.terminal = terminal_value(board)
                if node.terminal is not None:                 # game over: no model call needed
                    self._backup(path, node.terminal)
                    done += 1
                    for _ in path:
                        board.pop()
                    continue
                if id(node) in pending:                       # two playouts reached the same leaf
                    for _ in path:
                        board.pop()
                    break
                self._virtual_loss(path, +1)
                pending.add(id(node))
                batch.append((path, node, board.copy(stack=False)))
                for _ in path:
                    board.pop()
            if not batch:
                continue
            results = self.evaluate([b for _, _, b in batch])
            evals += len(batch)
            for (path, node, _), (mv, pr, v) in zip(batch, results):
                self._virtual_loss(path, -1)
                node.expand(mv, pr, v)
                self._backup(path, v)
                done += 1
        return self._result(root, done, evals)

    def _result(self, root: Node, done: int, evals: int) -> SearchResult:
        q = np.where(root.N > 0, root.W / np.maximum(root.N, 1), -2.0)
        best = int(np.lexsort((q, root.N))[-1])      # most visits, ties broken by value
        pv, node, i = [], root, best              # the line starts with the move actually chosen
        while True:
            pv.append(node.moves[i])
            node = node.children[i]
            if node is None or node.moves is None or node.N.sum() == 0:
                break
            i = int(np.argmax(node.N))
        value = float(q[best]) if root.N[best] > 0 else root.value
        visits = {m: int(n) for m, n in zip(root.moves, root.N)}
        return SearchResult(root.moves[best], value, done, evals, visits, pv)


def softmax_priors(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, np.float64) / temp
    x = np.exp(x - x.max())
    return x / x.sum()


def model_evaluator(player, prior_temp: float = 1.0) -> Evaluator:
    """Wraps chessr.inference.ModelPlayer: one batched forward pass per call."""
    def evaluate(boards: list[chess.Board]) -> list[Evaluation]:
        logits, wp = player.evaluate(boards)
        out = []
        for b, lg, w in zip(boards, logits, wp):
            moves = list(b.legal_moves)
            if not moves:
                out.append(([], np.zeros(0), 0.0))
                continue
            idx = np.fromiter((enc.move_to_index(m, b.turn) for m in moves), np.int64, len(moves))
            out.append((moves, softmax_priors(lg[idx], prior_temp), 2.0 * float(w) - 1.0))
        return out
    return evaluate
