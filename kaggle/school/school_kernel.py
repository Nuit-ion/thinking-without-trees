"""Kaggle script of step 8 (docs/IMAGINATION.md). It brings its code along, or fetches it when it starts: the TPU machine's queue takes a day, so that job is
handed in before the code is finished. Then it takes the branch READY of the project's public repository, waiting for it if it is not there yet. What it can read
are the data sets and outputs named when it was handed in, as they were then. kaggle/school/job.py of the code does the rest.
"""
import base64
import io
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

PLAN, PACKED, READY, WAIT = "", "", "kaggle-ready", 90          # what to do, the code or nothing, the branch, minutes to wait for it (kaggle/push_school.py)
T0 = time.time()
URL = f"https://codeload.github.com/Nuit-ion/thinking-without-trees/tar.gz/refs/heads/{READY}"
code, packed, last = "/kaggle/working/code", base64.b85decode(PACKED), None
while not packed:
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
            packed = r.read()
    except (urllib.error.URLError, OSError) as e:
        if str(e) != last:
            last = str(e)
            print(f"{(time.time() - T0) / 60:.1f} min: the code is not there yet ({last})", flush=True)
        if time.time() - T0 > 60 * WAIT:
            sys.exit("no code: stopping, so that no more free hours are wasted")
        time.sleep(30)
with tarfile.open(fileobj=io.BytesIO(packed)) as t:
    top = t.getnames()[0].split("/")[0]
    t.extractall("/kaggle/working/unpacked")
shutil.move(f"/kaggle/working/unpacked/{top}", code)
shutil.rmtree("/kaggle/working/unpacked", ignore_errors=True)
print(f"{(time.time() - T0) / 60:.1f} min: the code is here, {len(packed) / 1e6:.1f} MB", flush=True)
sys.exit(subprocess.run([sys.executable, "-u", f"{code}/kaggle/school/job.py", PLAN], env={**os.environ, "SCHOOL_T0": str(T0)}).returncode)
