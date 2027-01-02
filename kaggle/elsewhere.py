"""A job of ours on a machine that is not Kaggle's (docs/IMAGINATION.md, "A machine of our own for two days"). Runs there, with nothing but Python.

    python elsewhere.py fetch <list>          the job's input, from the links that kaggle/links.py has written down, to where Kaggle would have put it
    python elsewhere.py run <plan>            the job, as on Kaggle: with the code of the branch kaggle-ready; goes on when nobody is connected, and writes <plan>.log
    python elsewhere.py state                 what is running and since when, the last lines of every log, and how full the disk is; kaggle/watch.sh asks for it from home.
                                              Ends with 3 if nothing is running, and with 4 if the job has written nothing for 25 minutes
    python elsewhere.py pack <run>            the logs and data/runs/<run> as an archive, to standard output

A job looks for its input below /kaggle/input and writes to /kaggle/working. On a machine where these are simply made, as root, everything runs as it is.
"""
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(os.environ.get("ELSEWHERE", "/kaggle"))                       # only to try this script out somewhere else
CODE = "https://raw.githubusercontent.com/Nuit-ion/thinking-without-trees/kaggle-ready/kaggle/school/school_kernel.py"
AGENT = {"User-Agent": "Mozilla/5.0"}


def one(row: str) -> tuple:
    """Fetches one file, unless it is there, and unpacks it if it is a whole data set. -> bytes, and what went wrong."""
    where, url = row.rstrip("\n").split("\t")
    to = HERE / "input" / where
    done = to.with_suffix("") if where.endswith(".zip") and where.startswith("datasets/") else to
    if done.exists():
        return 0, ""
    to.parent.mkdir(parents=True, exist_ok=True)
    part, said = to.with_name(to.name + ".part"), ""
    for again in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r, open(part, "wb") as f:
                size = int(r.headers.get("Content-Length") or -1)
                shutil.copyfileobj(r, f, 1 << 22)
            got = part.stat().st_size
            if size not in (-1, got):
                raise OSError(f"{got:,} bytes instead of {size:,}")
            break
        except OSError as e:                                               # a link that does not hold is never shown: whoever has it has the file
            said = f"{where}: {type(e).__name__} {getattr(e, 'code', '')}"
            time.sleep(5 * (again + 1))
    else:
        return 0, said
    if done == to:
        part.rename(to)
        return got, ""
    box = done.with_name(done.name + ".unpacking")
    with zipfile.ZipFile(part) as z:
        names = z.namelist()
        for name in names:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                return 0, f"{where}: a name that leads out of its folder"
        with ThreadPoolExecutor(8) as pool:                                # every thread opens the file for itself
            list(pool.map(lambda k: zipfile.ZipFile(part).extractall(box, names[k::8]), range(8)))
    part.unlink()
    box.rename(done)
    return got, ""


def fetch(file: str):
    rows, t = [x for x in Path(file).read_text(encoding="utf-8").splitlines() if x], time.time()
    (HERE / "working").mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda x: not x.split("\t")[0].endswith(".zip"))          # the largest ones first
    with ThreadPoolExecutor(24) as pool:
        out = list(pool.map(one, rows))
    bad, size, s = [x for _, x in out if x], sum(n for n, _ in out) / 1e9, time.time() - t
    print(f"{len(rows) - len(bad)} of {len(rows)} files are here, {size:.2f} GB fetched in {s:.0f}s ({8 * size / max(s, 1):.1f} Gbit/s)")
    for x in bad[:20]:
        print("missing:", x)
    sys.exit(bool(bad))


def run(plan: str):
    work = HERE / "working"
    work.mkdir(parents=True, exist_ok=True)
    if any(alive()):
        sys.exit("a job is running already")
    with urllib.request.urlopen(urllib.request.Request(CODE, headers=AGENT), timeout=60) as r:
        text = r.read().decode("utf-8")
    line = 'PLAN, PACKED, READY, WAIT = "", "",'
    assert text.count(line) == 1
    (work / "school_kernel.py").write_text(text.replace(line, f'PLAN, PACKED, READY, WAIT = {plan!r}, "",'), encoding="utf-8")
    for old in ("code", "unpacked", "newer"):
        shutil.rmtree(work / old, ignore_errors=True)                      # of a job that was broken off
    with open(work / f"{plan}.log", "ab") as log:
        p = subprocess.Popen([sys.executable, "-u", str(work / "school_kernel.py")], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=work)
    print(f"{plan} has begun, process {p.pid}; it writes to {work / f'{plan}.log'}")


def up() -> float:
    """For how many seconds the machine has been running, and costing."""
    return float(Path("/proc/uptime").read_text().split()[0])


def alive():
    """(process, seconds it has been running) of the jobs started by `run`."""
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if str(HERE / "working/school_kernel.py") in p.read_text().split("\0"):
                began = int(p.with_name("stat").read_text().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
                yield int(p.parent.name), up() - began
        except OSError:                                                    # it has just ended
            pass


def state():
    jobs, silent = list(alive()), 0.0
    print("running: " + (", ".join(f"process {p} for {s / 3600:.2f} hours" for p, s in jobs) or "nothing") + (f"; the machine for {up() / 3600:.2f} hours" if Path("/proc/uptime").exists() else ""))
    for f in sorted((HERE / "working").glob("*.log"), key=lambda f: f.stat().st_mtime):
        silent = (time.time() - f.stat().st_mtime) / 60                    # the last one is the one that is written now
        print(f"== {f.name}, last written {silent:.0f} minutes ago")
        print("\n".join(x[:400] for x in f.read_text(errors="replace").splitlines()[-3:]))
    print(f"disk: {shutil.disk_usage(HERE).free / 1e9:.0f} GB free")
    sys.exit(3 if not jobs else 4 if silent > 25 else 0)


def pack(run: str):
    work = HERE / "working"
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as t:
        for f in [*sorted(work.glob("*.log")), work / "data/runs" / run]:
            if f.exists():
                t.add(f, f.relative_to(work).as_posix(), filter=lambda x: None if "/film" in x.name else x)


if __name__ == "__main__":
    {"fetch": fetch, "run": run, "state": state, "pack": pack}[sys.argv[1]](*sys.argv[2:])
