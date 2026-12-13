"""TFRecord serialisation and the tf.data input pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from . import encoding as enc
from .labels import PV_PLIES, Example

COMPRESSION = "GZIP"


# --------------------------------------------------------------------------- write
def _bytes(v: bytes):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))


def _ints(v):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=list(v)))


def _floats(v):
    return tf.train.Feature(float_list=tf.train.FloatList(value=list(v)))


def serialize(ex: Example) -> bytes:
    feats = {
        "tokens": _bytes(ex.tokens.astype(np.uint8).tobytes()),
        "legal": _bytes(ex.legal.astype("<i2").tobytes()),
        "best": _ints([ex.best]),
        "wp": _floats([ex.wp]),
        "mpv_moves": _ints(ex.mpv_moves),
        "mpv_wp": _floats(ex.mpv_wp),
        "depths": _ints(ex.depths),
        "depth_wp": _floats(ex.depth_wp),
        "knodes": _ints([ex.knodes]),
        "fen": _bytes(ex.fen.encode()),
        # best line padded with -1 to PV_PLIES (shards built before it was added lack the field)
        "pv": _ints((ex.pv + [-1] * PV_PLIES)[:PV_PLIES]),
    }
    return tf.train.Example(features=tf.train.Features(feature=feats)).SerializeToString()


def writer(path: Path) -> tf.io.TFRecordWriter:
    return tf.io.TFRecordWriter(str(path), options=tf.io.TFRecordOptions(compression_type=COMPRESSION))


# --------------------------------------------------------------------------- read
_SPEC = {
    "tokens": tf.io.FixedLenFeature([], tf.string),
    "legal": tf.io.FixedLenFeature([], tf.string),
    "best": tf.io.FixedLenFeature([], tf.int64),
    "wp": tf.io.FixedLenFeature([], tf.float32),
    "mpv_moves": tf.io.VarLenFeature(tf.int64),
    "mpv_wp": tf.io.VarLenFeature(tf.float32),
}


def hl_gauss(wp: tf.Tensor, n_bins: int, sigma_ratio: float = 0.75) -> tf.Tensor:
    """HL-Gauss soft target over n_bins equal bins on [0, 1] (Imani & White; used by ChessBench)."""
    edges = tf.linspace(0.0, 1.0, n_bins + 1)
    sigma = sigma_ratio / n_bins
    cdf = 0.5 * (1.0 + tf.math.erf((edges - wp[..., None]) / (sigma * np.sqrt(2.0))))
    probs = cdf[..., 1:] - cdf[..., :-1]
    return probs / tf.reduce_sum(probs, axis=-1, keepdims=True)


def parse_fn(n_value_bins: int):
    def _parse(serialized):
        f = tf.io.parse_single_example(serialized, _SPEC)
        tokens = tf.cast(tf.io.decode_raw(f["tokens"], tf.uint8), tf.int32)
        tokens = tf.reshape(tokens, [enc.N_TOKENS])
        legal_idx = tf.cast(tf.io.decode_raw(f["legal"], tf.int16), tf.int32)
        legal = tf.scatter_nd(legal_idx[:, None], tf.ones_like(legal_idx, tf.float32), [enc.N_MOVES])
        legal = tf.minimum(legal, 1.0)
        inputs = {"tokens": tokens, "legal": legal}
        targets = {
            "policy": tf.cast(f["best"], tf.int32),
            "value": hl_gauss(f["wp"], n_value_bins),
        }
        return inputs, targets

    return _parse


_MAX_LEGAL = 256  # the most legal moves in any chess position is 218
_TRAIN_SPEC = {k: _SPEC[k] for k in ("tokens", "legal", "best", "wp")}
_PV_SPEC = {"pv": tf.io.FixedLenFeature([PV_PLIES], tf.int64, default_value=[-1] * PV_PLIES)}


def parse_batch_fn(n_value_bins: int, with_pv: bool = False):
    """Vectorised version of parse_fn: parses a whole batch of serialized examples at once.
    Several times faster than per-example parsing, which matters on Kaggle's 4 CPU cores."""

    def _parse(serialized):
        f = tf.io.parse_example(serialized, {**_TRAIN_SPEC, **(_PV_SPEC if with_pv else {})})
        tokens = tf.cast(tf.io.decode_raw(f["tokens"], tf.uint8, fixed_length=enc.N_TOKENS), tf.int32)
        # legal-move ids are int16 strings of varying length: decode zero-padded, then keep the valid prefix
        idx = tf.cast(tf.io.decode_raw(f["legal"], tf.int16, fixed_length=2 * _MAX_LEGAL), tf.int32)
        valid = tf.sequence_mask(tf.strings.length(f["legal"]) // 2, _MAX_LEGAL)
        coords = tf.where(valid)
        rows = tf.cast(coords[:, 0], tf.int32)
        moves = tf.gather_nd(idx, coords)
        batch = tf.shape(serialized)[0]
        legal = tf.scatter_nd(tf.stack([rows, moves], axis=1), tf.ones_like(moves, tf.float32),
                              tf.stack([batch, enc.N_MOVES]))
        legal = tf.minimum(legal, 1.0)
        inputs = {"tokens": tokens, "legal": legal}
        targets = {"policy": tf.cast(f["best"], tf.int32), "value": hl_gauss(f["wp"], n_value_bins)}
        if with_pv:
            targets["pv"] = tf.cast(f["pv"], tf.int32)   # -1 = no move at that ply
        return inputs, targets

    return _parse


def _compression_of(pattern: str | list[str]) -> str:
    """Shards are written GZIP-compressed, but hosts such as Kaggle may store them decompressed."""
    patterns = [pattern] if isinstance(pattern, str) else list(pattern)
    files = sorted(f for p in patterns for f in tf.io.gfile.glob(p))
    if not files or any(not tf.io.gfile.glob(p) for p in patterns):
        raise FileNotFoundError(patterns)
    kinds = {f.endswith(".gz") for f in files}
    if len(kinds) > 1:
        raise ValueError(f"mixed compressed / uncompressed shards in {patterns}")
    return COMPRESSION if kinds.pop() else ""


def dataset(
    pattern: str | list[str],
    batch_size: int,
    n_value_bins: int,
    shuffle: bool = True,
    repeat: bool = True,
    shuffle_buffer: int = 200_000,
    seed: int | None = None,
    with_pv: bool = False,
) -> tf.data.Dataset:
    comp = _compression_of(pattern)
    files = tf.data.Dataset.list_files(pattern, shuffle=shuffle, seed=seed)
    ds = files.interleave(
        lambda p: tf.data.TFRecordDataset(p, compression_type=comp),
        cycle_length=8,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=not shuffle,
    )
    if repeat:
        ds = ds.repeat()
    if shuffle:
        ds = ds.shuffle(shuffle_buffer, seed=seed)
    ds = ds.batch(batch_size, drop_remainder=shuffle)
    ds = ds.map(parse_batch_fn(n_value_bins, with_pv), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def raw_records(pattern: str):
    """Iterate fully parsed records (for analysis / Phase 2 mining), as python dicts."""
    full = dict(
        _SPEC,
        depths=tf.io.VarLenFeature(tf.int64),
        depth_wp=tf.io.VarLenFeature(tf.float32),
        knodes=tf.io.FixedLenFeature([], tf.int64),
        fen=tf.io.FixedLenFeature([], tf.string),
    )
    for path in sorted(tf.io.gfile.glob(pattern)):
        for s in tf.data.TFRecordDataset(path, compression_type=COMPRESSION):
            f = tf.io.parse_single_example(s, full)
            yield {k: (tf.sparse.to_dense(v).numpy() if isinstance(v, tf.SparseTensor) else v.numpy())
                   for k, v in f.items()}
