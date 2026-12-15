"""Export a checkpoint for the phone/browser player (scripts/play_web/).

    python scripts/export_web.py --model data/runs/baseline_v0/best.keras --name baseline_v0
    python scripts/export_web.py --model data/runs/rl_long/last.keras --name rl_long
    then serve data/web, e.g. python -m http.server 8770 --directory data/web

A plain baseline, or a retrofit model at one look (k = 1), which is the same 12 blocks: its loops
and notes are not used and not exported. Each model goes to data/web/models/<name>/ and is added
to data/web/models.json, the page's list; the page itself is copied next to it.

Writes weights.json (every weight as float16, in base64, which is what the page loads), model.json (name, shape and
offset of each weight, plus the architecture) and test.json (Keras outputs on a few positions,
which the page checks itself against with ?selftest). Also writes pieces.json: the piece SVGs
from python-chess, so the page draws the same pieces on every phone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402
import chess.svg  # noqa: E402
import numpy as np  # noqa: E402

TEST_FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbqkb1r/pp1p1ppp/4pn2/2pP4/2P5/8/PP2PPPP/RNBQKBNR w KQkq c6 0 4",
    "8/2P5/8/8/8/2k5/8/K7 w - - 0 1",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 3 7",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "data/runs/baseline_v0/best.keras"))
    ap.add_argument("--web", default=str(ROOT / "data/web"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--label", help="shown on the page (default: the name)")
    a = ap.parse_args()
    web = Path(a.web)
    out = web / "models" / a.name
    out.mkdir(parents=True, exist_ok=True)

    from chessr import encoding as enc
    from chessr.inference import ModelPlayer

    player = ModelPlayer(a.model, k=1, float32=True)
    m, names = player.model, [l.name for l in player.model.layers]
    if "core" in names:                              # retrofit: prelude, core and coda are the 12 blocks
        def part(prefix):
            return [m.get_layer(n) for n in sorted((n for n in names if n.startswith(prefix)), key=lambda n: int(n.split("_")[1]))]
        blocks = part("prelude_") + list(m.get_layer("core").blocks) + part("coda_")
    else:
        blocks = [m.get_layer(f"block_{i}") for i in range(sum(n.startswith("block_") for n in names))]
    emb, head = m.get_layer("embed"), m.get_layer("policy_head")
    cfg = {"d_model": emb.d_model, "n_layers": len(blocks), "n_heads": blocks[0].n_heads, "ffn_mult": blocks[0].ffn_mult,
           "d_policy": head.d_policy, "rep": bool(emb.rep)}
    if emb.pad_tokens or blocks[0].gelu_approximate:
        raise SystemExit("the page has no filler tokens and uses exact gelu")
    named = [("embed/tok/embeddings", emb.tok.weights[0]), ("embed/pos/embeddings", emb.pos.weights[0])]
    for i, b in enumerate(blocks):
        named += [(f"block_{i}/{j:02d}", w) for j, w in enumerate(b.weights)]
    for n in ("final_ln", "policy_head", "value_head"):
        named += [(f"{n}/{j:02d}", w) for j, w in enumerate(m.get_layer(n).weights)]

    weights, blob, off = {}, [], 0
    for name, w in named:
        arr = np.asarray(w.numpy(), np.float32)
        h = arr.astype(np.float16)
        weights[name] = {"shape": list(arr.shape), "offset": off}
        blob.append(h.tobytes())
        off += h.size
    raw = b"".join(blob)
    # the artifact host serves no raw binary type, so the page loads the same bytes as base64 JSON
    import base64
    (out / "weights.json").write_text(json.dumps({"fp16_base64": base64.b64encode(raw).decode()}))
    (out / "model.json").write_text(json.dumps({"config": cfg, "weights": weights}))

    tests = []
    boards = [(fen, chess.Board(fen)) for fen in TEST_FENS]
    if cfg["rep"]:                                   # the same position, seen before in the game
        b = chess.Board()
        for u in ("g1f3", "g8f6", "f3g1", "f6g8"):
            b.push_uci(u)
        boards.append((b.fen(), b))
    for fen, b in boards:
        logits, wp = player.evaluate([b])
        legal = list(b.legal_moves)
        lg = [float(logits[0][enc.move_to_index(m, b.turn)]) for m in legal]
        tests.append({"fen": fen, "seen": b.is_repetition(2), "wp": float(wp[0]), "logits": {m.uci(): v for m, v in zip(legal, lg)}})
    (out / "test.json").write_text(json.dumps(tests))

    pieces = {}
    for sym in "PNBRQKpnbrqk":
        svg = chess.svg.piece(chess.Piece.from_symbol(sym), size=45)
        pieces[sym] = svg
    (web / "pieces.json").write_text(json.dumps(pieces))
    (web / "index.html").write_bytes((ROOT / "scripts/play_web/index.html").read_bytes())
    f = web / "models.json"
    listed = [x for x in (json.loads(f.read_text()) if f.exists() else []) if x["name"] != a.name]
    listed.insert(0, {"name": a.name, "label": a.label or a.name, "params": off})        # newest first: the page's default
    f.write_text(json.dumps(listed, indent=1))
    print(f"wrote {out}: {off:,} weights ({off * 2 / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
