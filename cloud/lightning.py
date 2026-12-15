"""Finish the loop model's learning from wins on a Lightning AI Studio, then switch the machine off.

1. On the free CPU machine, with the bundle uploaded to the home folder:
       git clone https://github.com/Nuit-ion/thinking-without-trees.git && cd thinking-without-trees
       python cloud/lightning.py setup ~/lightning_bundle.zip
   Installs everything, downloads Stockfish 19 (official release), and plays and trains a tiny
   round, so problems show up where they cost nothing.
2. Switch the Studio to one A100, then:
       nohup python cloud/lightning.py run > run.log 2>&1 &
       tail -f run.log
   Training continues from the saved round, the test games are played, everything is packed into
   rl_results.zip, and the Studio stops itself: when finished, after an error, or after --max-minutes.

Only the standard library here; the work runs in its own environment (.venv).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CHESSR_DATA", ROOT / "data"))
WIN = sys.platform == "win32"
PY = ROOT / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")
SF_URL = ("https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
          "stockfish-linux-x86-64-universal.tar.gz")
PACKAGES = ["keras==3.16.0", "jax[cuda12]==0.12.1", "tensorflow-cpu==2.22.0", "chess", "numpy"]
RUN = "rl_loops"
OLD = "fullloop_probe"          # the loop model before learning from wins


def say(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def stockfish() -> str | None:
    if os.environ.get("STOCKFISH"):
        return os.environ["STOCKFISH"]
    hits = [p for p in (ROOT / "engine").rglob("stockfish-linux*") if p.is_file() and p.stat().st_size > 1e6]
    return str(hits[0]) if hits else None


def sh(cmd, minutes: float, env=None) -> bool:
    """Run a command; kill it, and everything it started, after the time limit."""
    cmd = [str(c) for c in cmd]
    say("$", " ".join(cmd[:6]), "..." if len(cmd) > 6 else "")
    full = {**os.environ, "KERAS_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONUNBUFFERED": "1",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9", "CHESSR_DATA": str(DATA), **(env or {})}
    if stockfish():
        full["STOCKFISH"] = stockfish()
    t = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, env=full, start_new_session=not WIN)
    try:
        rc = p.wait(timeout=60 * minutes)
    except subprocess.TimeoutExpired:
        say(f"still going after {minutes:g} minutes: stopping it")
        if WIN:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        else:
            os.killpg(p.pid, 9)
        return False
    say(f"exit code {rc} after {(time.time() - t) / 60:.1f} min")
    return rc == 0


def stop_machine():
    """Stops this Studio (files are kept). Tries again if Lightning does not answer."""
    for i in range(5):
        try:
            from lightning_sdk import Studio
            say("switching the machine off")
            Studio().stop()
            return
        except Exception as e:
            say("could not switch off:", repr(e)[:300])
            time.sleep(20)
    say("!!! THE MACHINE IS STILL ON: stop it by hand in the Lightning website !!!")


def state(run: str) -> dict:
    return json.loads((DATA / "runs" / run / "state.json").read_text())


# --------------------------------------------------------------------------- steps
def check() -> bool:
    """The whole chain in miniature, on a copy: resume, play, learn, save, and a short duel."""
    src, dst = DATA / "runs" / RUN, DATA / "runs" / "check"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.rmtree(DATA / "matches" / "check", ignore_errors=True)
    shutil.copytree(src, dst)
    first = state(RUN)["round"]
    cfg = {**json.loads((src / "config.json").read_text()), "rounds": first + 1, "games": 4, "batch": 32, "micro": 2}
    (dst / "check.json").write_text(json.dumps(cfg))
    ok = sh([PY, "scripts/train_rl.py", "--run", "check", "--config", dst / "check.json", "--resume", "--workers", 2,
             "--group", 3], 25)
    ok = ok and state("check")["round"] == first + 1
    ok = ok and sh([PY, "scripts/arena.py", "--name", "check", "--n-openings", 2, "--workers", 1, "--duel",
                    f"new={dst / 'last.keras'}:8", f"old={DATA / 'runs' / OLD / 'last.keras'}:8"], 25)
    shutil.rmtree(dst, ignore_errors=True)
    return ok


def setup(bundle: str):
    say("installing")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv", "lightning-sdk"], check=True)
    uv = [sys.executable, "-m", "uv"]
    if not PY.exists():
        subprocess.run(uv + ["venv", "--python", "3.12", str(ROOT / ".venv")], check=True)
    subprocess.run(uv + ["pip", "install", "-q", "--python", str(PY), *PACKAGES], check=True)
    if not stockfish():
        say("downloading Stockfish 19")
        (ROOT / "engine").mkdir(exist_ok=True)
        tar = ROOT / "engine" / "sf.tar.gz"
        urllib.request.urlretrieve(SF_URL, tar)
        subprocess.run(["tar", "xzf", str(tar), "-C", str(ROOT / "engine")], check=True)
        tar.unlink()
    os.chmod(stockfish(), 0o755)
    name = subprocess.run([stockfish()], input="uci\nquit\n", capture_output=True, text=True).stdout
    if "Stockfish 19" not in name:
        sys.exit("Stockfish 19 does not run here:\n" + name[:500])
    say("unpacking", bundle)
    if (DATA / "runs" / RUN / "state.json").exists():
        say("models are already here: keeping them")
    else:
        with zipfile.ZipFile(Path(bundle).expanduser()) as z:
            z.extractall(DATA)
    try:                                   # can it switch itself off later? ask now, while it is free
        from lightning_sdk import Studio
        say("Lightning answers for this Studio:", Studio().name)
        can_stop = True
    except Exception as e:
        say("Lightning's package does not recognise this Studio:", repr(e)[:300])
        can_stop = False
    ok = check()
    say(f"SETUP {'OK' if ok and can_stop else 'FAILED'}: practice round {'ok' if ok else 'FAILED'}, "
        f"self switch-off {'ok' if can_stop else 'NOT AVAILABLE'}")
    sys.exit(0 if ok and can_stop else 1)


def run(max_minutes: float, keep_on: bool):
    if not shutil.which("nvidia-smi"):
        sys.exit("This machine has no GPU. Switch the Studio to one A100 first, then run this again.")
    t0 = time.time()

    def finish(why: str):
        say(f"{why}; {(time.time() - t0) / 60:.0f} minutes in all")
        if not keep_on:
            stop_machine()
    limit = threading.Timer(60 * max_minutes, lambda: (finish("TIME LIMIT"), os._exit(1)))
    limit.daemon = True
    limit.start()
    ok = False
    try:
        gpu = sh([PY, "-c", "import jax; d = jax.devices(); print(d); assert d[0].platform == 'gpu'"], 5)
        if not gpu:
            say("the software does not see the GPU")
            return
        cores = os.cpu_count() or 4
        workers = max(2, cores - 1)
        total = json.loads((DATA / "runs" / RUN / "config.json").read_text())["rounds"]
        for _ in range(2):                 # once more from the last saved round if it breaks
            if state(RUN)["round"] < total:
                sh([PY, "scripts/train_rl.py", "--run", RUN, "--config", "configs/rl_loops.json", "--resume",
                    "--precision", "mixed_bfloat16", "--workers", workers, "--group", 96, "--max-hours", 0.6], 42)
        if state(RUN)["round"] < total:
            say(f"training stopped at round {state(RUN)['round']} of {total}: no test games")
            return
        new, old = DATA / "runs" / RUN / "last.keras", DATA / "runs" / OLD / "last.keras"
        base = [PY, "scripts/arena.py", "--n-openings", 12500, "--workers", workers, "--group", 160]
        ok = sh(base + ["--name", "rl_loops_50k", "--player", f"rl_loops={new}:8"], 25)
        ok = sh(base + ["--name", "duel_rl_loops", "--duel", f"rl_loops={new}:8", f"loops={old}:8"], 18) and ok
    finally:
        out = ROOT / "rl_results.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for d in (DATA / "runs" / RUN, DATA / "matches" / "rl_loops_50k", DATA / "matches" / "duel_rl_loops"):
                for f in d.glob("*") if d.exists() else []:
                    if not f.name.startswith("round_"):
                        z.write(f, f.relative_to(DATA))
        say(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")
        finish("ALL DONE" if ok else "ENDED WITH PROBLEMS, see above")


def bundle(out: str):
    """On the computer that has the models: everything the Studio needs, in one file."""
    import tempfile
    files = [f"runs/{RUN}/{n}" for n in ("last.keras", "optimizer.npz", "state.json", "log.csv", "config.json")]
    files += ["eval/book_10ply.epd", "rl/starts.epd"]
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(out, "w") as z:
        for f in files:
            z.write(DATA / f, f)
        slim = Path(tmp) / "last.keras"          # without its optimizer, which nothing here needs
        code = ("import sys, keras; sys.path.insert(0, '.'); import chessr.retrofit; "
                "keras.saving.load_model(sys.argv[1], compile=False).save(sys.argv[2])")
        subprocess.run([str(PY), "-c", code, str(DATA / "runs" / OLD / "last.keras"), str(slim)], cwd=ROOT, check=True,
                       env={**os.environ, "KERAS_BACKEND": "jax"})
        z.write(slim, f"runs/{OLD}/last.keras")
    say(f"{out}: {Path(out).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("setup").add_argument("bundle")
    sub.add_parser("bundle").add_argument("out")
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--max-minutes", type=float, default=80)
    r.add_argument("--keep-on", action="store_true", help="do not switch the machine off")
    a = ap.parse_args()
    if a.what == "setup":
        setup(a.bundle)
    elif a.what == "bundle":
        bundle(a.out)
    elif a.what == "check":
        sys.exit(0 if check() else 1)
    else:
        run(a.max_minutes, a.keep_on)
