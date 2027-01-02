"""Leela's networks take our networks' exam (docs/IMAGINATION.md, "Who sees better?"): builds her program lc0 from its source, fetches her networks, and has each look once at every board (scripts/exam.py).

    python scripts/leela.py [--place /tmp/leela] [--until 200] [--only leela_256,leela_512]

For a machine of Kaggle's, not for the laptop. It fetches, all with the author's yes: lc0 0.32.1 and its file formats from github.com; the libraries it is built with, abseil (github.com), Eigen (gitlab.com) and, if the
machine has none, zlib (zlib.net); the build tools meson and ninja from pypi.org; the networks from storage.lczero.org. The networks' licence is stated nowhere: nothing of them leaves the machine but the answers.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LC0, TAG, FROM = "https://github.com/LeelaChessZero/lc0", "v0.32.1", "https://storage.lczero.org/files/networks-contrib/"
# who: (file, width, blocks), smallest first: what the time does not allow is missing at the end. https://lczero.org/play/networks/bestnets
NETWORKS = {"leela_256": ("t1-256x10-distilled-swa-2432500.pb.gz", 256, 10),
            "leela_512": ("big-transformers/t3-512x15x16h-distill2-swa-03477500.pb.gz", 512, 15),
            "leela_768": ("BT3-768x15x24h-swa-2790000.pb.gz", 768, 15),
            "leela_1024": ("big-transformers/BT4-1024x15x32h-swa-6147500.pb.gz", 1024, 15)}
T0 = time.time()


def say(*a):
    print(f"  {(time.time() - T0) / 60:.1f} min:", *a, flush=True)


def sh(command, **more):
    """A command of several tries: what it needs comes over the net."""
    for k in range(4):
        r = subprocess.run(command, shell=True, stdin=subprocess.DEVNULL, capture_output=True, text=True, **more)
        if r.returncode == 0:
            return r.stdout
        say(f"try {k + 1} of '{command[:90]}' ended with {r.returncode}:", (r.stdout + r.stderr)[-1500:])
        time.sleep(10)
    sys.exit(f"it does not work: {command}")


def build(place: Path) -> Path:
    """lc0 with its plain processor backend."""
    src, out = place / "lc0", place / "lc0/build/lc0"
    sh(f"{sys.executable} -m pip install -q meson ninja")
    if not src.exists():
        sh(f"rm -rf {src} && git clone -q --depth 1 --branch {TAG} {LC0} {src} && cd {src} && git submodule -q update --init --depth 1")
    off = " ".join(f"-D{x}=false" for x in ("gtest", "plain_cuda", "cudnn", "opencl", "dx", "onnx", "ispc", "python_bindings"))
    sh(f"cd {src} && (test -f build/build.ninja || {sys.executable} -m mesonbuild.mesonmain setup build --buildtype release {off})")
    sh(f"cd {src} && {sys.executable} -m ninja -C build lc0")
    known = sh(f"printf 'uci\\nquit\\n' | timeout 60 {out} 2>/dev/null | grep -E '^id name|^option name (WeightsFile|Backend|Threads|UCI_ShowWDL) '").strip()
    say("built with", sh("g++ --version | head -1").strip(), "| it says:", known.replace("\n", " | ")[:900])
    return out


def fetch(place: Path, name: str) -> Path:
    to = place / Path(name).name
    for k in range(4):
        try:
            with urllib.request.urlopen(FROM + name, timeout=120) as r, open(to, "wb") as f:
                size, mark = int(r.headers["Content-Length"]), hashlib.sha256()
                while part := r.read(1 << 20):
                    f.write(part)
                    mark.update(part)
            assert to.stat().st_size == size, f"{to.stat().st_size} of {size} bytes"
            say(f"fetched {to.name}, {size / 1e6:.1f} MB, sha256 {mark.hexdigest()[:16]}")
            return to
        except (OSError, AssertionError) as e:
            say(f"try {k + 1} for {to.name}: {e}")
            time.sleep(10)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", default="/tmp/leela")
    ap.add_argument("--until", type=float, default=200, help="minutes, all of it")
    ap.add_argument("--only", default=",".join(NETWORKS))
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    place, cores = Path(a.place), os.cpu_count()
    place.mkdir(parents=True, exist_ok=True)
    engine = build(place)
    for who in a.only.split(","):
        left = a.until - (time.time() - T0) / 60
        f = fetch(place, NETWORKS[who][0]) if left > 10 else None
        if f is None:
            say(f"{who}: left out")
            continue
        # one look at a time, every copy of the program on its own processor; "eigen" is the backend that needs no other library
        subprocess.run([sys.executable, str(ROOT / "scripts/exam.py"), "take", "--engine", str(engine), "--name", who, "--processes", str(cores), "--minutes", f"{left - 3:.1f}", "--n", str(a.n),
                        *(x for o in (f"WeightsFile={f}", "Backend=eigen", "Threads=1") for x in ("--option", o))], stdin=subprocess.DEVNULL)
        f.unlink()
        say(f"{who} is through")


if __name__ == "__main__":
    main()
