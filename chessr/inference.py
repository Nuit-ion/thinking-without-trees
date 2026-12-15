"""Run a trained model on python-chess boards (used by puzzle eval and the UCI wrapper)."""
from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

from . import encoding as enc
from .labels import winprob_to_cp


def _has_gpu() -> bool:
    import keras
    if keras.backend.backend() == "jax":
        import jax
        return any(d.platform == "gpu" for d in jax.devices())
    import tensorflow as tf
    return bool(tf.config.list_physical_devices("GPU"))


class ModelPlayer:
    """k: loop count for a Thinker checkpoint (ignored by the baseline).
    float32: compute precision. GPU training saves mixed-precision (float16) models; CPUs only
    emulate float16 (~20x slower), so by default a model is rebuilt in float32 when no GPU is
    visible. The stored weights are float32 either way, so nothing is lost."""

    def __init__(self, path: str | Path, k: int = 8, float32: bool | None = None):
        import json
        import zipfile

        import keras

        from . import model as _model  # noqa: F401  (registers custom layers)
        from . import retrofit as _retrofit  # noqa: F401
        from . import scratchpad as _scratchpad  # noqa: F401
        from . import thinker as _thinker

        with zipfile.ZipFile(path) as z:
            config = z.read("config.json").decode()
        mixed = "mixed_float16" in config
        if float32 is None:
            float32 = mixed and not _has_gpu()
        if mixed and float32:
            # same architecture with every layer in float32, then the archive's weights
            self.model = keras.saving.deserialize_keras_object(json.loads(config.replace("mixed_float16", "float32")))
            self.model.load_weights(str(path))
        else:
            if mixed:
                keras.mixed_precision.set_global_policy("mixed_float16")
            self.model = keras.saving.load_model(str(path), compile=False)
        if "k" not in self.model.input and any(l.name == "core" for l in self.model.layers):
            self.model = _thinker.play_model(self.model)   # a readout (training) checkpoint
        self.k = k
        self.looped = "k" in self.model.input
        self.rep = any(getattr(l, "rep", False) for l in self.model.layers)   # sees repetitions
        n_bins = self.model.output["value"].shape[-1]
        self.centers = (np.arange(n_bins, dtype=np.float32) + 0.5) / n_bins

    BUCKETS = (1, 16, 64, 256, 512)

    def evaluate(self, boards: list[chess.Board]):
        """Returns (policy logits over the vocab, side-to-move win prob) for each board.
        Batches are padded to a few fixed sizes so the compiled graph is reused, not rebuilt for
        every new batch size (puzzle scoring shrinks its batch as puzzles finish)."""
        n = len(boards)
        size = next((b for b in self.BUCKETS if b >= n), n)
        boards = list(boards) + [boards[-1]] * (size - n)
        tokens = np.stack([enc.encode_board(b, self.rep and b.is_repetition(2)) for b in boards]).astype(np.int32)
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
        return np.asarray(out["policy"])[:n], wp[:n]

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
