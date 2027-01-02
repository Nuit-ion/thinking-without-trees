"""DeepMind's networks in our exam: boards and moves are written down as they do it, and the network is calculated as they do it (against their own program the 9M's answers agree to a millionth, see docs/IMAGINATION.md)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from deepmind import NUMBER, move_numbers, network, written  # noqa: E402


def test_boards_and_moves():
    back = {n: c for c, n in NUMBER.items()}

    def text(fen):
        return "".join(back[n] for n in written(fen))
    assert text("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") == "wrnbqkbnrpppppppp" + "." * 32 + "PPPPPPPPRNBQKBNR" + "KQkq" + ".." + "0.." + "1.."
    assert text("4k3/8/8/3pP3/8/8/8/4K2R w K d6 12 134") == "w....k..." + "." * 16 + "." * 3 + "pP" + "." * 3 + "." * 24 + "....K..R" + "K..." + "d6" + "12." + "134"
    m = move_numbers()
    assert len(m) == 1968 and len(set(m.values())) == 1968
    # from a1: the queen's 21 squares in the order of the board, then the knight's two
    assert [m[x] for x in ("a1b1", "a1h1", "a1a2", "a1b2", "a1h8", "a1c2", "a1b3", "b1a1")] == [0, 6, 7, 8, 20, 21, 22, 23]
    assert m["h7h8n"] - m["a7a8q"] == m["h2h1n"] - m["a2a1q"] and m["a7a8q"] - m["a2a1q"] == 88 and m["b7a8q"] - m["b7b8q"] == 4 and m["b7c8q"] - m["b7b8q"] == 8


def test_only_the_last_place_is_asked():
    """The short way through the last block gives what the long way gives, block by block, and a move changes the answer."""
    r, d, heads, blocks = np.random.default_rng(3), 16, 4, 2
    w = {"embed.embeddings": r.normal(size=(50, d)), "embed_1.embeddings": r.normal(size=(79, d))}
    for k in range(2 * blocks + 1):
        w |= {f"layer_norm{f'_{k}' if k else ''}.scale": 1 + r.normal(size=d) / 9, f"layer_norm{f'_{k}' if k else ''}.offset": r.normal(size=d) / 9}
    for k in range(blocks):
        w |= {f"multi_head_dot_product_attention{f'_{k}' if k else ''}/linear{f'_{j}' if j else ''}.w": r.normal(size=(d, d)) / 4 for j in range(4)}
        w |= {f"linear{f'_{3 * k + j}' if 3 * k + j else ''}.w": r.normal(size=(d, 4 * d) if j < 2 else (4 * d, d)) / 8 for j in range(3)}
    w |= {f"linear_{3 * blocks}.w": r.normal(size=(d, 8)), f"linear_{3 * blocks}.b": r.normal(size=8)}
    x = r.integers(0, 50, (3, 79))
    got = np.asarray(network(w, heads)(x))

    def name(kind, k):
        return f"{kind}{f'_{k}' if k else ''}"

    def norm(h, k):
        return (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5) * w[name("layer_norm", k) + ".scale"] + w[name("layer_norm", k) + ".offset"]

    def soft(a):
        e = np.exp(a - a.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    for row, (chance, spread) in zip(x, got):
        h = w["embed.embeddings"][row] * np.sqrt(d) + w["embed_1.embeddings"]
        for k in range(blocks):
            z, a, out = norm(h, 2 * k), name("multi_head_dot_product_attention", k) + "/", np.zeros_like(h)
            q, key, v = (z @ w[a + n + ".w"] for n in ("linear", "linear_1", "linear_2"))
            for s in range(heads):
                c = slice(s * d // heads, (s + 1) * d // heads)
                out[:, c] = soft(q[:, c] @ key[:, c].T / np.sqrt(d // heads)) @ v[:, c]
            h = h + out @ w[a + "linear_3.w"]
            z = norm(h, 2 * k + 1)
            u = z @ w[name("linear", 3 * k) + ".w"]
            h = h + (u / (1 + np.exp(-u)) * (z @ w[name("linear", 3 * k + 1) + ".w"])) @ w[name("linear", 3 * k + 2) + ".w"]
        p, c = soft(norm(h[-1], 2 * blocks) @ w[f"linear_{3 * blocks}.w"] + w[f"linear_{3 * blocks}.b"]), (np.arange(8) + 0.5) / 8
        assert abs(chance - p @ c) < 1e-5 and abs(spread - np.sqrt(p @ (c - p @ c) ** 2)) < 1e-5
    other = x.copy()
    other[:, -1] = (other[:, -1] + 1) % 50
    assert (np.abs(np.asarray(network(w, heads)(other)) - got)[:, 0] > 1e-5).all()
