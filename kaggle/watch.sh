#!/bin/bash
# watch.sh <run> <folder here> [minutes between two looks] [looks between two fetches]
# Looks after a job on a machine of our own (kaggle/elsewhere.py) from the computer at home, for that machine costs as much while it waits as while it works. Fetches what
# is in the job's data/runs/<run> every now and then, and ends as soon as somebody has to do something: the job is over, or has gone silent, or the machine does not answer.
#   FAR   how to get a command there, e.g. FAR="ssh root@1.2.3.4 docker exec rocm"         PY   the Python there (python3)
run=$1; to=$2; every=${3:-5}; fetch=${4:-12}; PY=${PY:-python3}; lost=0; n=0; mkdir -p "$to"
get() {
  timeout 900 $FAR "$PY /kaggle/elsewhere.py pack $run" </dev/null 2>/dev/null > "$to/coming.tar" \
    && tar xf "$to/coming.tar" -C "$to" --force-local && echo "$(date '+%d.%m. %H:%M') fetched $(($(stat -c %s "$to/coming.tar") / 1000000)) MB"
  rm -f "$to/coming.tar"
}
while true; do
  said=$(timeout 90 $FAR "$PY /kaggle/elsewhere.py state" </dev/null 2>/dev/null); rc=$?
  case $rc in
    0) lost=0; [ $((n % fetch)) = 0 ] && { echo "$(date '+%d.%m. %H:%M') $(echo "$said" | head -1)"; [ $n -gt 0 ] && get; };;
    3) echo "OVER"; echo "$said"; get; exit 0;;
    4) echo "SILENT: a job that hangs costs money"; echo "$said"; get; exit 4;;
    *) lost=$((lost + 1)); echo "$(date '+%d.%m. %H:%M') no answer ($rc)"; [ $lost -ge 4 ] && { echo "THE MACHINE DOES NOT ANSWER: it costs money all the same"; exit 5; };;
  esac
  n=$((n + 1)); sleep $((60 * every))
done
