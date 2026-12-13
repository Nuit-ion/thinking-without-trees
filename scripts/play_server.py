"""Play against a trained model in the browser.

    python scripts/play_server.py --model data/runs/baseline_v0/best.keras
    then open http://localhost:8765

The model plays searchless (one forward pass per move), as in the Elo tests. The page shows
what it was thinking: its top candidate moves with their policy probabilities and its
win-probability estimate. Standard library server; python-chess does the rules.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402
import numpy as np  # noqa: E402

PAGE = Path(__file__).resolve().parent / "play" / "index.html"
_player = None
_lock = threading.Lock()


def _status(b: chess.Board) -> str:
    if b.is_checkmate():
        return "checkmate"
    if b.is_stalemate():
        return "stalemate"
    if b.is_insufficient_material():
        return "draw: insufficient material"
    if b.can_claim_threefold_repetition():
        return "draw: repetition"
    if b.can_claim_fifty_moves():
        return "draw: 50-move rule"
    return ""


def _think(b: chess.Board, k: int) -> dict:
    """The model's view of a position: top moves (policy over legal moves) and win prob."""
    from chessr import encoding as enc
    with _lock:
        _player.k = k
        logits, wp = _player.evaluate([b])
    legal = list(b.legal_moves)
    idx = np.array([enc.move_to_index(m, b.turn) for m in legal])
    lg = logits[0][idx].astype(np.float64)
    p = np.exp(lg - lg.max())
    p /= p.sum()
    order = np.argsort(-p)
    top = [{"uci": legal[i].uci(), "san": b.san(legal[i]), "p": round(float(p[i]), 4)}
           for i in order[:6]]
    return {"best": top[0]["uci"], "top": top, "wp": round(float(wp[0]), 4)}


def _state(moves: list[str], model_color: str, k: int) -> dict:
    b = chess.Board()
    sans = []
    for u in moves:
        m = chess.Move.from_uci(u)
        if m not in b.legal_moves:
            raise ValueError(f"illegal move {u}")
        sans.append(b.san(m))
        b.push(m)
    thought = None
    model_turn = (b.turn == chess.WHITE) == (model_color == "white")
    if model_turn and not _status(b):
        thought = _think(b, k)
        m = chess.Move.from_uci(thought["best"])
        thought["san"] = b.san(m)
        thought["fen_before"] = b.fen()
        sans.append(b.san(m))
        b.push(m)
        moves = moves + [m.uci()]
    pieces = {chess.square_name(s): p.symbol() for s, p in b.piece_map().items()}
    return {"moves": moves, "sans": sans, "fen": b.fen(), "pieces": pieces,
            "turn": "white" if b.turn else "black", "legal": [m.uci() for m in b.legal_moves],
            "check": b.is_check(), "status": _status(b), "thought": thought,
            "last": moves[-1] if moves else None}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self._send(200, json.dumps(self.server.info).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/state":
            return self._send(404, b"not found", "text/plain")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            res = _state(list(req.get("moves", [])), req.get("model_color", "black"),
                         int(req.get("k", 8)))
            self._send(200, json.dumps(res).encode(), "application/json")
        except Exception as e:  # bad move list etc.
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "data/runs/baseline_v0/best.keras"))
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    global _player
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from chessr.inference import ModelPlayer
    print(f"loading {a.model} ...", flush=True)
    _player = ModelPlayer(a.model)
    _think(chess.Board(), 8)  # warm-up so the first move is quick
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.info = {"model": f"{Path(a.model).parent.name}/{Path(a.model).stem}",
                "looped": bool(_player.looped)}
    print(f"ready: http://localhost:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
