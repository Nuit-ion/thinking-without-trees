"""Run a trained model on python-chess boards (used by puzzle eval and the UCI wrapper)."""
from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

from . import encoding as enc
from .labels import winprob_to_cp


class ModelPlayer:
    """k: loop count for a Thinker checkpoint (ignored by the baseline)."""

    def __init__(self, path: str | Path, k: int = 8):
        import keras

        from . import model as _model  # noqa: F401  (registers custom layers)
        from . import thinker as _thinker  # noqa: F401

        import zipfile

        with zipfile.ZipFile(path) as z:   # GPU runs save mixed-precision models; load them the same way
            if "mixed_float16" in z.read("config.json").decode():
                keras.mixed_precision.set_global_policy("mixed_float16")
        self.model = keras.saving.load_model(str(path), compile=False)
        self.k = k
        self.looped = "k" in self.model.input
        n_bins = self.model.output["value"].shape[-1]
        self.centers = (np.arange(n_bins, dtype=np.float32) + 0.5) / n_bins

    def evaluate(self, boards: list[chess.Board]):
        """Returns (policy logits over the vocab, side-to-move win prob) for each board."""
        tokens = np.stack([enc.encode_board(b) for b in boards]).astype(np.int32)
        legal = np.zeros((len(boards), enc.N_MOVES), np.float32)
        for i, b in enumerate(boards):
            legal[i, enc.legal_move_indices(b)] = 1.0
        x = {"tokens": tokens, "legal": legal}
        if self.looped:
            x["k"] = np.full((len(boards), 1), self.k, np.int32)
        out = self.model.predict_on_batch(x)
        v = np.asarray(out["value"], np.float64)
        v = np.exp(v - v.max(-1, keepdims=True))
        wp = (v / v.sum(-1, keepdims=True)) @ self.centers
        return np.asarray(out["policy"]), wp

    def best_moves(self, boards: list[chess.Board], batch: int = 512) -> list[tuple[chess.Move, float]]:
        res = []
        for i in range(0, len(boards), batch):
            chunk = boards[i:i + batch]
            logits, wp = self.evaluate(chunk)
            for b, lg, w in zip(chunk, logits, wp):
                res.append((enc.index_to_move(int(lg.argmax()), b.turn), float(w)))
        return res

    def best_move(self, board: chess.Board) -> tuple[chess.Move, int]:
        mv, wp = self.best_moves([board])[0]
        return mv, winprob_to_cp(wp)
