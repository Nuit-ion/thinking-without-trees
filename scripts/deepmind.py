"""DeepMind's networks take our networks' exam (docs/IMAGINATION.md, "Who sees better?"): what is each move worth, at one look?

    python scripts/deepmind.py --only 136M [--place /tmp/deepmind] [--until 200]
    python scripts/deepmind.py --local data/external/dm9m_av/9M/6400000/params --name dm_9M [--n 200]        a network that is there already

For a machine of Kaggle's, not for the laptop (but the 9M may). It fetches, only with the author's yes, 136M.zip (1.01 GB) or 270M.zip (2.01 GB) from storage.googleapis.com/searchless_chess/checkpoints, where
DeepMind has put them for everybody (github.com/google-deepmind/searchless_chess; the weights are CC-BY 4.0). Nothing of theirs is needed besides: the checkpoint is read with tensorstore, and the network is small
enough to be written down here. It reads 79 numbers, a 0 to start with, the board as 77 characters, and the move, and says at the last place how likely each of 128 steps of the winning chance is.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from exam import EXAM, OUT, boards, over, save  # noqa: E402

FROM, STEP = "https://storage.googleapis.com/searchless_chess/checkpoints/", 6_400_000
NUMBER = {c: i for i, c in enumerate("0123456789abcdefghpnrkqPBNRQKw.")}
T0 = time.time()


def say(*a):
    print(f"  {(time.time() - T0) / 60:.1f} min:", *a, flush=True)


def written(fen) -> list:
    """The board as they write it: who moves, the 64 squares, castling, the square of a pawn that may be taken in passing, both counters."""
    board, side, castling, passing, half, full = fen.split()
    s = side + "".join("." * int(c) if c.isdigit() else c for c in board if c != "/")
    return [NUMBER[c] for c in s + castling.replace("-", "").ljust(4, ".") + passing.replace("-", "").ljust(2, ".") + half.ljust(3, ".") + full.ljust(3, ".")]


def move_numbers() -> dict:
    """Their numbers for the moves: from every square where a queen and then where a knight could go, then the promotions."""
    import chess
    b, out, files = chess.BaseBoard.empty(), [], "abcdefgh"
    for a in chess.SQUARES:
        for piece in "QN":
            b.set_piece_at(a, chess.Piece.from_symbol(piece))
            out += [chess.square_name(a) + chess.square_name(z) for z in b.attacks(a)]
        b.remove_piece_at(a)
    for start, end in ("21", "78"):
        for i, f in enumerate(files):
            out += [f + start + g + end + p for g in (f, *files[max(i - 1, 0):i], *files[i + 1:i + 2]) for p in "qrbn"]
    return {m: k for k, m in enumerate(out)}


def weights(folder) -> dict:
    """{name: array} of a checkpoint of theirs"""
    import tensorstore as ts
    base = Path(folder).resolve().as_uri() + "/"
    names = sorted(k.decode().removesuffix("/.zarray") for k in ts.KvStore.open({"driver": "ocdbt", "base": base}).result().list().result() if k.endswith(b"/.zarray"))
    jobs = {n: ts.open({"driver": "zarr", "kvstore": {"driver": "ocdbt", "base": base, "path": n + "/"}}, open=True).result().read() for n in names}
    return {n: np.asarray(x.result()) for n, x in jobs.items()}


def network(w, heads=8):
    """look(numbers of 79 places) -> (chance of the side that moves, how unsure it is)"""
    import jax
    import jax.numpy as jnp
    w = {k.replace("/", ".").replace("~.", ""): jnp.asarray(v, jnp.float32) for k, v in w.items()}

    def get(kind, k, what):
        return w[f"{kind}{f'_{k}' if k else ''}.{what}"]
    blocks = sum(k.startswith("multi_head_dot_product_attention") and k.endswith("linear.w") for k in w)
    width, steps = w["embed.embeddings"].shape[1], w[f"linear_{3 * blocks}.w"].shape[1]
    print(f"{sum(x.size for x in w.values()):,} weights, {blocks} blocks, {width} wide", flush=True)

    def norm(x, k):
        x = x - x.mean(-1, keepdims=True)
        return x / jnp.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * get("layer_norm", k, "scale") + get("layer_norm", k, "offset")

    @jax.jit
    def look(x):
        h = w["embed.embeddings"][x] * math.sqrt(width) + w["embed_1.embeddings"][:x.shape[1]]
        for k in range(blocks):
            z, a = norm(h, 2 * k), f"multi_head_dot_product_attention{f'_{k}' if k else ''}."
            if k == blocks - 1:                                           # only the last place is asked
                h = h[:, -1:]
            q, key, v = (jnp.reshape(y @ w[a + m + ".w"], (*y.shape[:2], heads, width // heads)) for y, m in ((z[:, -h.shape[1]:], "linear"), (z, "linear_1"), (z, "linear_2")))
            share = jax.nn.softmax(jnp.einsum("bthd,bThd->bhtT", q, key) / math.sqrt(width // heads), -1)
            h = h + jnp.reshape(jnp.einsum("bhtT,bThd->bthd", share, v), h.shape) @ w[a + "linear_3.w"]
            z = norm(h, 2 * k + 1)
            h = h + (jax.nn.silu(z @ get("linear", 3 * k, "w")) * (z @ get("linear", 3 * k + 1, "w"))) @ get("linear", 3 * k + 2, "w")
        z = norm(h[:, -1], 2 * blocks)
        p = jax.nn.softmax(z @ get("linear", 3 * blocks, "w") + get("linear", 3 * blocks, "b"), -1)
        c = (jnp.arange(steps) + 0.5) / steps
        chance = p @ c
        return jnp.stack([chance, jnp.sqrt((p * (c - chance[:, None]) ** 2).sum(-1))], -1)
    return look


def take(a, name, folder):
    rows, number, t = boards(a.positions)[:a.n or None], move_numbers(), time.time()
    look, x = network(weights(folder)), []
    for _, _, b in rows:
        before = b.copy()
        move = before.pop()
        x.append([0, *written(before.fen()), number[move.uci()]])
    x, got, said = np.array(x, np.int32), [], 1
    for s in range(0, len(x), a.batch):
        part = x[s:s + a.batch]
        got.append(np.asarray(look(np.pad(part, ((0, a.batch - len(part)), (0, 0)))))[:len(part)])
        if time.time() - t > 300 * said:
            said += 1
            say(f"{s + len(part):,} of {len(x):,} moves")
        if time.time() - T0 > 60 * a.until:
            say("no more time")
            break
    got = np.concatenate(got).tolist()
    value = save(a.out, name, 1 + max(i for i, _, _ in rows), [(i, j, *v) if (r := over(b)) is None else (i, j, r, math.nan) for (i, j, b), v in zip(rows, got)], nodes=1)
    there = np.array([r + [np.nan] * (4 - len(r)) for r in json.loads((EXAM / "labels.json").read_text())])[:len(value)]
    k = np.isfinite(value) & np.isfinite(there)
    say(f"{name}: {k.sum():,} moves in {time.time() - t:.0f}s, mean chance {value[k].mean():.3f}; Stockfish's values go along with it to {np.corrcoef(value[k], there[k])[0, 1]:.3f}")
    return value


def fetch(place, name) -> Path:
    place.mkdir(parents=True, exist_ok=True)
    to = place / f"{name}.zip"
    for k in range(4):
        try:
            with urllib.request.urlopen(FROM + to.name, timeout=120) as r, open(to, "wb") as f:
                size, mark = int(r.headers["Content-Length"]), hashlib.sha256()
                while part := r.read(1 << 22):
                    f.write(part)
                    mark.update(part)
            assert to.stat().st_size == size, f"{to.stat().st_size} of {size} bytes"
            break
        except (OSError, AssertionError) as e:
            say(f"try {k + 1} for {to.name}: {e}")
            time.sleep(10)
    else:
        sys.exit(f"{to.name} does not come")
    with zipfile.ZipFile(to) as z:
        inside = [x for x in z.namelist() if f"/{STEP}/params/" in f"/{x}"]
        z.extractall(place, inside)
    to.unlink()
    say(f"fetched {to.name}, {size / 1e6:.0f} MB, sha256 {mark.hexdigest()[:16]}, {len(inside)} files taken out")
    return next(x for x in place.rglob("params") if x.parent.name == str(STEP) and name in x.parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="136M,270M")
    ap.add_argument("--local", help="the folder of a checkpoint that is there already")
    ap.add_argument("--name", default="dm_local")
    ap.add_argument("--place", default="/tmp/deepmind")
    ap.add_argument("--positions", default=str(EXAM / "positions.json"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--until", type=float, default=300, help="minutes, all of it")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args(argv)
    if a.local:
        return take(a, a.name, a.local)
    for x in a.only.split(","):
        take(a, f"dm_{x}", fetch(Path(a.place), x))


if __name__ == "__main__":
    main()
