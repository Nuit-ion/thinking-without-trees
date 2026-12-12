"""Create and push the next Kaggle training session for a run.

Session 1 is the notebook yousifion/chessr-baseline-v0. Session N (N >= 2) is a new private
notebook yousifion/chessr-baseline-v0-sN whose input includes session N-1's output, so
train_kernel.py finds the previous run directory and resumes from it.

    python kaggle/push_session.py --session 2 --backend jax --dry-run   # check only
    python kaggle/push_session.py --session 2 --backend jax             # push and start

Before pushing it checks that the previous session finished (COMPLETE) and that its output
contains the run's state.json and last.keras.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAGGLE = str(Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle"))
USER = "yousifion"
BASE = "chessr-baseline-v0"
RUN = "baseline_v0"


def kernel_id(n: int) -> str:
    return f"{USER}/{BASE}" if n == 1 else f"{USER}/{BASE}-s{n}"


def kaggle(*args: str) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    return (r.stdout or "") + (r.stderr or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--backend", choices=["jax", "tensorflow"], default="jax")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.session < 2:
        sys.exit("session 1 already exists; this creates sessions 2+")

    prev = kernel_id(a.session - 1)
    status = kaggle("kernels", "status", prev)
    print(status.strip())
    files = kaggle("kernels", "files", prev, "--page-size", "200")
    # `kernels files` lists bare file names (no run directory), one per line
    names = {line.split()[0] for line in files.splitlines() if line.strip()}
    has_state = "state.json" in names
    has_ckpt = "last.keras" in names
    print(f"previous output: state.json {'found' if has_state else 'MISSING'}, last.keras {'found' if has_ckpt else 'MISSING'}")
    if "COMPLETE" not in status or not (has_state and has_ckpt):
        sys.exit("previous session has not finished with a checkpoint; not pushing")

    out = HERE / "sessions" / f"s{a.session}"
    out.mkdir(parents=True, exist_ok=True)
    code = (HERE / "train_kernel.py").read_text()
    code = re.sub(r'^BACKEND = ".*"$', f'BACKEND = "{a.backend}"', code, count=1, flags=re.M)
    (out / "train_kernel.py").write_text(code)
    meta = json.loads((HERE / "kernel-metadata.json").read_text())
    meta.update(id=kernel_id(a.session), title=f"{BASE.replace('-', ' ')} s{a.session}",
                kernel_sources=[prev])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"prepared {out}: {meta['id']} <- {prev}, backend {a.backend}")
    if a.dry_run:
        return
    print(kaggle("kernels", "push", "-p", str(out), "--accelerator", "NvidiaTeslaT4").strip())


if __name__ == "__main__":
    main()
