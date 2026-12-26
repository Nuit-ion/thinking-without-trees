"""Step 8, what the school teaches with, as arrays (docs/IMAGINATION.md).

    singles    a position, one move, what the board after it is worth. DeepMind's ChessBench, "action_value" (Ruoss et al. 2024,
               https://github.com/google-deepmind/searchless_chess, CC-BY 4.0): any legal move, valued by Stockfish 16
    families   one of our own positions (Lichess' database of evaluations), its three to five best moves, what each is worth
    practice   the eleven boards of step 7 (scripts/make_practice.py), the moves being those that tempt the network

Every value is the win chance of the side to move on the board it belongs to, on step 7's curve, 1 / (1 + 10 ** (-centipawns / 400)), in the centipawns of
Stockfish 19. The two others come on Lichess' curve and in the centipawns of other versions, and are bent to it (SCALE). Nothing here needs
TensorFlow, so any number of processes can read at once.
"""
from __future__ import annotations

import gzip
import math
import struct
import threading
import time
import urllib.request

import numpy as np

from . import encoding as enc
from .dreamlearn import board_hash
from .labels import _LICHESS_K

URL = "https://storage.googleapis.com/searchless_chess/data/train/action_value-{:05d}-of-02148_data.bag"
N_FILES, KIDS = 2148, 5                                        # of DeepMind's data; the most moves of a family
# centipawns of the sources, and what they are in Stockfish 19's; between two of these a straight line, after the last one as many more (scripts/fit_curves.py)
SCALE = {
    "DeepMind": ((0, 36, 64, 91, 125, 160, 203, 259, 361, 539, 768), (0, 33, 58, 92, 134, 188, 258, 364, 524, 731, 949)),
    "database": ((0, 25, 49, 75, 107, 150, 207, 276, 389, 554, 920), (0, 32, 58, 91, 132, 185, 255, 351, 516, 705, 933)),
}
_ID = np.full((64, 64, 5), -1, np.int16)
for (_f, _t, _p), _i in enc.MOVE_TO_INDEX.items():
    _ID[_f, _t, 0 if _p is None else 1 + enc.PROMO_PIECES.index(_p)] = _i
_PIECE, _NEW = np.zeros(256, np.uint8), np.zeros(256, np.uint8)
for _i, _c in enumerate("PNBRQKpnbrqk"):
    _PIECE[ord(_c)] = _i + 1
for _i, _c in enumerate("qrbn"):
    _NEW[ord(_c)] = _i + 1


def our_curve(p, source: str | None = None) -> np.ndarray:
    """A win chance on Lichess' curve -> the same centipawns, or Stockfish 19's for those of a source, on step 7's curve."""
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    c = np.log(p / (1 - p)) / _LICHESS_K
    if source:
        (x, y), size = SCALE[source], np.abs(c)
        c = np.sign(c) * (np.interp(size, x, y) + np.maximum(size - x[-1], 0))
    return (1 / (1 + np.exp(-c * (math.log(10) / 400)))).astype(np.float32)


def key_of(tokens) -> np.ndarray:
    """(n, 68) -> (n,) uint64: the same for the same position, whatever its clock."""
    h = board_hash(np.concatenate([tokens[:, :66], tokens[:, 67:] & 1], 1)).astype(np.uint64)
    return h[:, 0] << np.uint64(32) | h[:, 1]


def among(keys, apart) -> np.ndarray:
    """Which of these keys are in the sorted array `apart`."""
    if not len(apart):
        return np.zeros(len(keys), bool)
    return apart[np.minimum(np.searchsorted(apart, keys), len(apart) - 1)] == keys


def legal_bits(ids: list) -> np.ndarray:
    """Lists of allowed moves -> (n, 235), a bit for every move."""
    x = np.zeros((len(ids), enc.N_MOVES), np.uint8)
    x[np.repeat(np.arange(len(ids)), [len(i) for i in ids]), np.concatenate(ids).astype(np.int64)] = 1
    return np.packbits(x, axis=1)


# ------------------------------------------------------------------ DeepMind's files
def _some(raw, begins, ends):
    """A record: length of the FEN, the FEN, length of the move, the move in UCI, the mover's win chance after it (big-endian double)."""
    window = np.lib.stride_tricks.sliding_window_view
    n = raw[begins].astype(np.int64)
    m = raw[begins + 1 + n].astype(np.int64)
    whole = (begins + 10 + n + m == ends) & ((m == 4) | (m == 5))
    c = window(raw, 72)[begins + 1]                                                 # the board: at most 64 pieces and gaps, 7 slashes
    long = (c == 32).argmax(1)
    board = np.arange(72) < long[:, None]
    piece, gap = (c >= 65) & board, (c >= 49) & (c <= 56) & board
    wide = np.where(gap, c - 48, piece).astype(np.uint8)
    at = np.cumsum(wide, 1, dtype=np.uint8)
    whole &= (at[:, -1] == 64) & (long > 0)
    at -= wide                                                                      # from a8 to h1, as a FEN counts
    t = window(raw, 20)[np.minimum(begins + 1 + long, len(raw) - 20)]               # " w KQkq e3 12 34"
    white, field = t[:, 1] == ord("w"), np.cumsum(t == 32, 1)
    tokens = np.zeros((len(n), 68), np.uint8)
    row, col = np.nonzero(piece)
    square, what = at[row, col], _PIECE[c[row, col]]
    ok = square < 64
    row, square, what = row[ok], square[ok], what[ok]
    mine = white[row]
    tokens[row, np.where(mine, square ^ 56, square)] = np.where(mine, what, (what + 5) % 12 + 1)
    has = [((t == ord(x)) & (field == 2)).any(1) for x in "KQkq"]
    for i in range(4):
        tokens[:, 64] |= np.where(white, has[i], has[(i + 2) % 4]).astype(np.uint8) << i
    first = (field == 3).argmax(1) + 1
    ep = t[np.arange(len(t)), np.minimum(first, 19)]
    tokens[:, 65] = np.where((ep >= 97) & (ep <= 104), ep - 96, 0)
    clock = np.zeros(len(t), np.int64)
    for i in range(20):
        clock = np.where((field[:, i] == 4) & (t[:, i] != 32), clock * 10 + t[:, i] - 48, clock)
    tokens[:, 66], tokens[:, 67] = np.clip(clock, 0, enc.HALFMOVE_CAP), ~white
    u = window(raw, 5)[begins + 2 + n].astype(np.int64)
    a, b = u[:, 0] - 97 + 8 * (u[:, 1] - 49), u[:, 2] - 97 + 8 * (u[:, 3] - 49)
    whole &= (a >= 0) & (a < 64) & (b >= 0) & (b < 64)
    a, b = np.where(whole, a, 0), np.where(whole, b, 0)
    move = _ID[np.where(white, a, a ^ 56), np.where(white, b, b ^ 56), np.where(m == 5, _NEW[u[:, 4]], 0)]
    p = window(raw, 8)[ends - 8].copy().view(">f8")[:, 0]
    whole &= (move >= 0) & np.isfinite(p) & (p >= 0) & (p <= 1)
    return tokens[whole], move[whole], our_curve(1 - p[whole], "DeepMind")


def bag_rows(raw: bytes, chunk: int = 50000, most: int | None = None) -> dict:
    """One of DeepMind's .bag files (records, then where each of them ends) -> tokens (n, 68), move (n,), value (n,): what the board after the move
    is worth for the side that moves there. Records that are not what they should be are left out."""
    x = np.frombuffer(raw, np.uint8)
    ends = np.frombuffer(raw, "<u8", offset=struct.unpack("<Q", raw[-8:])[0]).astype(np.int64)[:most]
    begins = np.r_[0, ends[:-1]]
    parts = [_some(x, begins[i:i + chunk], ends[i:i + chunk]) for i in range(0, len(ends), chunk)]
    return {k: np.concatenate(v) for k, v in zip(("tokens", "move", "value"), zip(*parts))}


def fetch(url: str, tries: int = 6) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
                raw = r.read()
                if len(raw) == int(r.headers["Content-Length"]):
                    return raw
        except OSError as e:                                   # urllib's errors are among them
            last = e
        time.sleep(5 * (i + 1))
    raise OSError(f"{url}: {last if 'last' in locals() else 'cut short'}")


def size_of(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


# ------------------------------------------------------------------ our own positions
def _example():
    """tf.train.Example without TensorFlow."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    F, f = descriptor_pb2.FieldDescriptorProto, descriptor_pb2.FileDescriptorProto(name="chessr_example.proto", package="chessr", syntax="proto3")

    def message(name, *fields, into=f.message_type):
        m = into.add(name=name)
        for i, (field, kind, many) in enumerate(fields):
            m.field.add(name=field, number=i + 1, label=F.LABEL_REPEATED if many else F.LABEL_OPTIONAL,
                        **({"type": F.TYPE_MESSAGE, "type_name": ".chessr." + kind} if isinstance(kind, str) else {"type": kind}))
        return m
    for name, kind in (("BytesList", F.TYPE_BYTES), ("FloatList", F.TYPE_FLOAT), ("Int64List", F.TYPE_INT64)):
        message(name, ("value", kind, True))
    message("Feature", ("bytes_list", "BytesList", False), ("float_list", "FloatList", False), ("int64_list", "Int64List", False))
    features = message("Features", ("feature", "Features.FeatureEntry", True))
    message("FeatureEntry", ("key", F.TYPE_STRING, False), ("value", "Feature", False), into=features.nested_type).options.map_entry = True
    message("Example", ("features", "Features", False))
    pool = descriptor_pool.DescriptorPool()
    pool.Add(f)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("chessr.Example"))


def shard_rows(path, least: int = 3, most: int | None = None) -> dict:
    """A shard of our own positions -> families: tokens (n, 68), legal (n, 235: bits), moves (n, KIDS; the best first, -1: none), value (n, 1 + KIDS: the
    position itself, then the board after each move, nan: none). Only positions with at least `least` valued moves."""
    Example, i, tokens, legal, moves, value = _example(), 0, [], [], [], []
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        raw = f.read()
    while i < len(raw) and (most is None or len(tokens) < most):
        n = struct.unpack_from("<Q", raw, i)[0]                # a TFRecord: length, its checksum, the data, its checksum
        x = Example.FromString(raw[i + 12:i + 12 + n]).features.feature
        i += 16 + n
        if len(x["mpv_moves"].int64_list.value) < least:
            continue
        m = {}                                                 # the database names a move twice now and then: the better line counts
        for a, v in zip(x["mpv_moves"].int64_list.value, x["mpv_wp"].float_list.value):
            m.setdefault(a, v)
        if len(m) >= least:
            m, none = list(m.items())[:KIDS], KIDS - len(m)
            tokens.append(x["tokens"].bytes_list.value[0])
            legal.append(np.frombuffer(x["legal"].bytes_list.value[0], "<i2"))
            moves.append([a for a, _ in m] + [-1] * none)
            value.append([1 - x["wp"].float_list.value[0], *(v for _, v in m), *[np.nan] * none])
    if not tokens:
        return {"tokens": np.zeros((0, 68), np.uint8), "legal": np.zeros((0, 235), np.uint8), "moves": np.zeros((0, KIDS), np.int16),
                "value": np.zeros((0, 1 + KIDS), np.float32)}
    v = np.array(value, np.float64)                            # all of them for the side that has just moved, then turned round
    return {"tokens": np.frombuffer(b"".join(tokens), np.uint8).reshape(-1, 68), "legal": legal_bits(legal), "moves": np.array(moves, np.int16),
            "value": np.where(np.isnan(v), np.nan, our_curve(1 - np.nan_to_num(v), "database")).astype(np.float32)}


def without(rows: dict, apart) -> dict:
    """The rows whose position is not one of those kept apart for the checks."""
    ok = ~among(key_of(rows["tokens"]), apart)
    return rows if ok.all() else {k: v[ok] for k, v in rows.items()}


# ------------------------------------------------------------------ handing them out
class Shelf:
    """Rows that can be shown again and again, in a new random order every time. More can be added while it is in use, up to `room` rows.
    often: how often a row may be shown on average before no more are handed out (None comes back then). fresh: rows that were never shown come first, as
    they came; for rows that go on coming in, of which the last ones would otherwise wait for their turn until the lesson is over."""

    def __init__(self, room: int, seed: int = 0, often: float | None = None, fresh: bool = False):
        self.room, self.often, self.rng, self.lock = room, often, np.random.default_rng(seed), threading.Lock()
        self.fresh, self.first = fresh, 0                       # the first row that was never shown
        self.rows, self.n, self.shown, self.order = None, 0, 0, np.zeros(0, np.int64)

    def add(self, rows: dict):
        with self.lock:
            n = min(len(next(iter(rows.values()))), self.room - self.n)
            if n <= 0:
                return
            if self.rows is None:
                self.rows = {k: np.empty((self.room, *v.shape[1:]), v.dtype) for k, v in rows.items()}               # memory is only taken when it is filled
            for k, v in self.rows.items():
                v[self.n:self.n + n] = rows[k][:n]
            self.n += n

    def draw(self, n: int) -> dict | None:
        with self.lock:
            if not self.n or self.often is not None and self.shown + n > self.often * self.n:
                return None
            k = min(n, self.n - self.first) if self.fresh else 0
            new, self.first = np.arange(self.first, self.first + k), self.first + k
            while len(self.order) < n - k:
                self.order = np.concatenate([self.order, self.rng.permutation(self.first if self.fresh else self.n)])
            i, self.order = np.concatenate([np.sort(self.order[:n - k]), new]), self.order[n - k:]
            self.shown += n
            return {k: v[i] for k, v in self.rows.items()}


class Stream:
    """Rows that come in a random order already and are handed out as they come; when they have run out, once more from the start."""

    def __init__(self):
        self.parts, self.at, self.shown, self.n, self.lock = [], (0, 0), 0, 0, threading.Lock()

    def add(self, rows: dict):
        if len(rows["tokens"]):
            with self.lock:
                self.parts.append(rows)
                self.n += len(rows["tokens"])

    def left(self) -> int:
        """Rows that have not been shown yet."""
        return max(self.n - self.shown, 0)

    def draw(self, n: int) -> dict | None:
        with self.lock:
            if not self.parts:
                return None
            out, (p, i), want = [], self.at, n
            while want:
                part = self.parts[p]
                k = min(want, len(part["tokens"]) - i)
                out.append({c: v[i:i + k] for c, v in part.items()})
                want, i = want - k, i + k
                if i == len(part["tokens"]):
                    p, i = (p + 1) % len(self.parts), 0
            self.at, self.shown = (p, i), self.shown + n
            return {c: np.concatenate([o[c] for o in out]) for c in out[0]}
