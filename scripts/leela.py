"""Leela's networks take our networks' exam (docs/IMAGINATION.md, "Who sees better?"): builds her program lc0 from its source, fetches her networks, and has each look once at every board (scripts/exam.py).

    python scripts/leela.py [--place /tmp/leela] [--until 200] [--only leela_256,leela_512]

For a machine of Kaggle's, not for the laptop. It fetches, all with the author's yes: lc0 0.32.1 and its file formats from github.com; the libraries it is built with, abseil (github.com), Eigen (gitlab.com) and, if the
machine has none, zlib (zlib.net); the build tools meson and ninja from pypi.org; the networks from huggingface.co/LeelaChessZero, the project's page there (its own server storage.lczero.org turns programs away, so it
is left alone). The networks' licence is stated nowhere: nothing of them leaves the machine but the answers.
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
LC0, TAG, FROM = "https://github.com/LeelaChessZero/lc0", "v0.32.1", "https://huggingface.co/LeelaChessZero/"
# who: (file, the beginning of its sha256 as the page states it), width x blocks x heads in the name, smallest first: what the time does not allow is missing at the end
NETWORKS = {"leela_256": ("T1-10Lx256D/resolve/main/t1-256x10-distilled-swa-2432500.pb.gz", "bc27a6cae8ad36f2"),
            "leela_512": ("t1-512dx15l/resolve/main/t1-512x15x8h-distilled-swa-3395000.pb.gz", "1fdb1519e5b02e03"),
            "leela_768": ("BT3/resolve/main/BT3-768x15x24h-swa-2790000.pb.gz", "e3067757d1fc2dfc"),
            "leela_1024": ("BT4/resolve/main/BT4-1024x15x32h-swa-6147500.pb.gz", "66e6c1b5308c3423")}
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


def fetch(place: Path, name: str, sha: str) -> Path:
    to = place / Path(name).name
    for k in range(4):
        try:
            with urllib.request.urlopen(FROM + name, timeout=120) as r, open(to, "wb") as f:
                size, mark = int(r.headers["Content-Length"]), hashlib.sha256()
                while part := r.read(1 << 20):
                    f.write(part)
                    mark.update(part)
            assert to.stat().st_size == size and mark.hexdigest().startswith(sha), f"{to.stat().st_size} of {size} bytes, sha256 {mark.hexdigest()[:16]} and not {sha}"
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
        f = fetch(place, *NETWORKS[who]) if left > 10 else None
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
