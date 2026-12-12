"""Minimal UCI wrapper so cutechess-cli can play a trained model.

Searchless: one forward pass per move ("nodes 1"). `go` limits are ignored.
The model loads in a background thread so `uci` answers immediately; `isready`
waits for it.

    python scripts/uci_engine.py --model data/runs/baseline_v0/best.keras
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # many engine processes: keep them on CPU
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402


def send(line: str):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--k", type=int, default=8, help="loop count for a Thinker checkpoint")
    a = ap.parse_args()

    holder: dict = {}

    def load():
        from chessr.inference import ModelPlayer
        holder["p"] = ModelPlayer(a.model, k=a.k)
        holder["p"].best_move(chess.Board())  # warm up / trace

    loader = threading.Thread(target=load, daemon=True)
    loader.start()
    board = chess.Board()
    name = a.name or Path(a.model).parent.name

    for raw in sys.stdin:
        parts = raw.strip().split()
        if not parts:
            continue
        cmd = parts[0]
        if cmd == "uci":
            send(f"id name chessr-{name}")
            send("id author chessr")
            send("uciok")
        elif cmd == "isready":
            loader.join()
            send("readyok")
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            if parts[1] == "startpos":
                board, rest = chess.Board(), parts[2:]
            else:
                end = parts.index("moves") if "moves" in parts else len(parts)
                board, rest = chess.Board(" ".join(parts[2:end])), parts[end:]
            if rest and rest[0] == "moves":
                for u in rest[1:]:
                    board.push_uci(u)
        elif cmd == "go":
            loader.join()
            mv, cp = holder["p"].best_move(board)
            send(f"info depth 1 nodes 1 score cp {cp} pv {mv.uci()}")
            send(f"bestmove {mv.uci()}")
        elif cmd == "quit":
            break
        # setoption / stop / ponderhit: nothing to do for a searchless player


if __name__ == "__main__":
    main()
