"""Kaggle script: the base practises on the moves that tempt it (docs/IMAGINATION.md, step 7).

Input: yousifion/chessr-practice (code archive, models, positions; places.json says where each file belongs) and what earlier jobs made.
Runs PLAN["steps"] (kaggle/push_practice.py) one after another; {data}, {root} and {made} in their arguments stand for the data folder, the
code and everything that was handed in. A step with "after" runs only if that mark was passed, one with "unless" only if it was not (or never
measured), one with "until" gets the hours that are left until then. Output: /kaggle/working/data/practice/, data/runs/, data/matches/
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

PLAN = {}   # filled in by kaggle/push_practice.py
T0 = time.time()


def say(*a):
    print(time.strftime("[%H:%M:%S]"), f"{(time.time() - T0) / 60:.1f} min:", *a, flush=True)


say("cores", os.cpu_count(), "memory", os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2 ** 30, "GB")
root, data = "/kaggle/working/code", "/kaggle/working/data"
places = glob.glob("/kaggle/input/**/places.json", recursive=True)[0]
src, places = os.path.dirname(places), json.load(open(places))
if os.path.exists(f"{src}/chessr_code.tar.gz"):
    with tarfile.open(f"{src}/chessr_code.tar.gz") as t:
        t.extractall(root)
else:                                       # Kaggle unpacks archives itself: copy, so the code can be run from a writable place
    shutil.copytree(os.path.dirname(os.path.dirname(glob.glob(f"{src}/**/chessr/baselearn.py", recursive=True)[0])), root)
for name, to in places.items():
    os.makedirs(os.path.dirname(f"{data}/{to}"), exist_ok=True)
    shutil.copy(f"{src}/{name}", f"{data}/{to}")
for f in glob.glob("/kaggle/input/**/data/runs/*", recursive=True):       # networks, planners and marks of earlier jobs
    shutil.copytree(f, f"{data}/runs/{os.path.basename(f)}", ignore=shutil.ignore_patterns("*.keras"), dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess", "keras==3.16.0"], check=True)
env = {**os.environ, "KERAS_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "3", "CHESSR_DATA": data, "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9",
       "JAX_COMPILATION_CACHE_DIR": "/tmp/jax_cache", **PLAN.get("env", {})}
if PLAN.get("stockfish", True):
    sf = "/kaggle/working/sf"
    for _ in range(6):                      # a hiccup of the download must not end the job
        if not subprocess.run(f"mkdir -p {sf} && cd {sf} && wget -q https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
                              "stockfish-linux-x86-64-universal.tar.gz -O sf.tgz && tar xzf sf.tgz && rm sf.tgz", shell=True).returncode:
            break
        time.sleep(30)
    engine = [p for p in glob.glob(f"{sf}/**/stockfish*", recursive=True) if os.path.isfile(p) and os.path.getsize(p) > 1e6][0]
    os.chmod(engine, 0o755)
    env["STOCKFISH"] = engine
if PLAN.get("needs"):
    r = subprocess.run([sys.executable, "-c", "import jax, keras; print('jax', jax.__version__, 'keras', keras.__version__, jax.devices())"],
                       env=env, capture_output=True, text=True)
    say(r.stdout.strip()[:120], "...", r.stdout.strip()[-60:], r.stderr.strip()[-300:])
    if PLAN["needs"] not in r.stdout:
        sys.exit(f"no {PLAN['needs']} here: stopping, so that no free hours are wasted")
bad, stopped = 0, False
for s in PLAN["steps"]:
    args = [str(x).replace("{data}", data).replace("{root}", root).replace("{made}", "/kaggle/input") for x in s["args"]]
    if stopped and "unless" not in s:
        continue
    if "after" in s or "unless" in s:
        mark = f"{data}/{s.get('after') or s['unless']}"
        passed = os.path.exists(mark) and bool(json.load(open(mark)).get("passed"))
        if passed != ("after" in s):
            say(f"not run, its mark was {'' if passed else 'not '}passed:", s["script"], " ".join(args))
            continue
    minutes = s.get("minutes", 60)
    if "until" in s:
        hours = s["until"] - (time.time() - T0) / 3600
        if hours < 0.3:
            say("not run, no time left:", s["script"], " ".join(args))
            continue
        args, minutes = args + ["--max-hours", f"{hours:.3f}"], 60 * hours + 15
    say("==", s["script"], " ".join(args))
    try:
        rc = subprocess.run([sys.executable, "-u", f"{root}/scripts/{s['script']}", *args], env={**env, **s.get("env", {})}, cwd=root,
                            timeout=60 * minutes).returncode
    except subprocess.TimeoutExpired:
        rc = "stopped: out of time"
    kept = [os.path.getsize(f) for f in glob.glob("/tmp/jax_cache/*")]
    say("exit", rc, f"({len(kept)} compiled programs kept, {sum(kept) / 1e6:.0f} MB)")
    bad += bool(rc)
    if rc and s.get("must"):
        say("stopping here, but for what does not need it")
        stopped = True
for d in ("code", "sf"):
    shutil.rmtree(f"/kaggle/working/{d}", ignore_errors=True)
for to in places.values():                  # only what this job made goes out
    os.remove(f"{data}/{to}")
say("done" if not bad else f"done, but {bad} of the steps went wrong")
