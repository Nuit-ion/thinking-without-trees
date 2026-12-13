"""Minimal UCI wrapper so cutechess-cli can play a trained model.

Searchless by default: one forward pass per move ("nodes 1"). With --search-nodes N (or a
`go nodes N` from the GUI) it runs a batched PUCT search of N nodes over the model's policy
and value heads (chessr/search.py), comparable with Stockfish at `nodes=N`.
The model loads in a background thread, so `uci` and `isready` answer at once; the first `go` waits for it.

    python scripts/uci_engine.py --model data/runs/baseline_v0/best.keras
    python scripts/uci_engine.py --model data/runs/baseline_v0/best.keras --search-nodes 800 --gpu
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# Send stderr (TensorFlow's start-up chatter) to a file: a GUI that pipes stderr but never reads
# it would otherwise fill the pipe and block the engine for good (seen on Windows).
_err = open(os.environ.get("CHESSR_ENGINE_LOG", os.devnull), "a")
os.dup2(_err.fileno(), 2)
sys.stderr = _err
if "--gpu" not in sys.argv:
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
    ap.add_argument("--search-nodes", type=int, default=0, help="PUCT search budget per move (0 = searchless)")
    ap.add_argument("--batch", type=int, default=16, help="positions evaluated together during search")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--gpu", action="store_true", help="let this engine use the GPU (one engine per GPU)")
    a = ap.parse_args()

    holder: dict = {}

    def load():
        from chessr.inference import ModelPlayer
        from chessr.search import PUCT, SearchConfig, model_evaluator
        holder["p"] = ModelPlayer(a.model, k=a.k)
        holder["s"] = PUCT(model_evaluator(holder["p"]), SearchConfig(c_puct=a.cpuct, batch_size=a.batch))
        holder["p"].best_move(chess.Board())  # warm up / trace
        if a.search_nodes:
            holder["s"].run(chess.Board(), nodes=2 * a.batch)  # trace the batched shapes too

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
            # answer at once: GUIs such as cutechess give up on a slow ping, and loading
            # TensorFlow takes longer than they wait. `go` waits for the model instead.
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
            nodes = int(parts[parts.index("nodes") + 1]) if "nodes" in parts else a.search_nodes
            if nodes > 1:
                from chessr.labels import winprob_to_cp
                res = holder["s"].run(board, nodes=nodes)
                cp = winprob_to_cp((res.value + 1) / 2)
                pv = " ".join(m.uci() for m in res.pv)
                send(f"info depth {len(res.pv)} nodes {res.nodes} score cp {cp} pv {pv}")
                send(f"bestmove {res.move.uci()}")
            else:
                mv, cp = holder["p"].best_move(board)
                send(f"info depth 1 nodes 1 score cp {cp} pv {mv.uci()}")
                send(f"bestmove {mv.uci()}")
        elif cmd == "quit":
            break
        # setoption / stop / ponderhit: nothing to do for a searchless player


if __name__ == "__main__":
    main()
