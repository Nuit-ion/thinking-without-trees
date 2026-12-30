"""What the TPU's compiler thinks of the lesson's step, asked on a machine without a TPU (docs/IMAGINATION.md, step 9).

    python scripts/tpu_cost.py --shape 24,24,104 --portions 8 --steps 8
    python scripts/tpu_cost.py --blocks 2,4 --portions 1,4,8,16                 only the network, with so many blocks: compiled in a fraction of the time

Needs libtpu, the version that belongs to the JAX that is installed. The step is compiled for the eight chips of a TPU v5e; nothing is run. Printed: how long that took, how
much memory a chip needs, and how the compiler expects a step's time to be spent: every instruction of the compiled program has an estimate in cycles of the chip, here
added up by kind, those inside loops as often as they are run. These are the compiler's own expectations, not measurements. For those there is `film`, which scripts/school.py
uses once in a job (--film), and `measured`:

    python scripts/tpu_cost.py --measured data/kaggle/school_wide_more/data/runs/wide_more/speed
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("KERAS_BACKEND", "jax")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CLOCK = 1.5e9                                                      # cycles a second of a v5e chip


def computations(text: str) -> dict:
    """The compiled program's parts: name -> its instructions, one a line."""
    out, name = {}, None
    for line in text.splitlines():
        if (m := re.match(r"(?:ENTRY )?%?([\w.\-]+) \(.*->.*\{\s*$", line)):
            name = m[1]
            out[name] = []
        elif line.startswith("}"):
            name = None
        elif name:
            out[name].append(line)
    return out


def spent(text: str):
    """(cycles by kind, the most expensive instructions) of one run of the program; loops count as often as the compiler knows they are run."""
    parts, total, single = computations(text), collections.Counter(), []
    entry = re.search(r"ENTRY %?([\w.\-]+)", text)[1]

    def walk(name, times):
        for line in parts.get(name, ()):
            if (m := re.search(r"\bwhile\(.*body=%?([\w.\-]+)", line)):
                n = re.search(r'"known_trip_count":\{"n":"(\d+)"\}', line)
                walk(m[1], times * int(n[1]) if n else times)
                continue
            if (m := re.search(r"\b(?:call|conditional)\(.*(?:to_apply|calls)=%?([\w.\-]+)", line)):
                walk(m[1], times)
                continue
            c = re.search(r'"estimated_cycles":"(\d+)"', line)
            if not c:
                continue
            what = re.search(r"= .*?\s([a-z][\w\-]*)\(", line)
            kind = what[1] if what else "?"
            if kind == "fusion":
                f = re.search(r"kind=(\w+)", line)
                inside = parts.get(re.search(r"calls=%?([\w.\-]+)", line)[1], [])
                ops = [x for x in ("convolution", "dot", "gather", "scatter", "reduce", "transpose", "exponential", "erf", "dynamic-update-slice", "dynamic-slice") if any(f" {x}(" in y for y in inside)]
                kind = f"{f[1] if f else 'fusion'}: {'+'.join(ops) or 'plain'}"
            total[kind] += times * int(c[1])
            source = re.search(r'op_name="([^"]*)"', line)
            single.append((times * int(c[1]), times, kind, re.sub(r"\{[^{}]*\}", "", line.strip())[:110], source[1][-110:] if source else ""))
    walk(entry, 1)
    return total, sorted(single, reverse=True)


def show(name: str, made, steps: int, boards: int, top: int) -> float:
    """Prints what the compiler expects of a program that takes `steps` steps -> milliseconds a step."""
    total, single = spent(made.as_text())
    ms, use = sum(total.values()) / steps / CLOCK * 1e3, made.memory_analysis()
    print(f"\n=== {name}: {getattr(use, 'temp_size_in_bytes', 0) / 1e9:.2f} GB for what is calculated in between; expected {ms:.1f} ms a step, {boards / max(ms, 1e-9) * 1e3:,.0f} boards a second")
    for kind, c in total.most_common(14):
        print(f"  {c / steps / CLOCK * 1e3:7.2f} ms  {kind}")
    for c, times, kind, line, source in single[:top]:
        print(f"  {c / steps / CLOCK * 1e3:7.2f} ms {times:6d} times  {kind[:40]:40s} {line} | {source}")
    print(json.dumps({"name": name, "ms": ms, "by kind": {x: c / steps / CLOCK * 1e3 for x, c in total.items()}}), flush=True)
    return ms


def alone(a, chip):
    """The wide network's way there and back over the boards of one chip, as in chessr/schoollearn.py, without everything else a step does."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import SingleDeviceSharding

    from chessr import encoding as enc, paths
    from chessr.fastwide import PER_BLOCK, wide_functions
    with np.load(paths.RUNS / "wide/school.npz") as z:              # its relations are kept apart from the other arrays, in the net they come first in every block
        rest, near = ([z[f"{c}{i}"].shape for i in range(sum(k[0] == c and k[1:].isdigit() for k in z.files))] for c in "ar")
    shapes, own = rest[:2], PER_BLOCK - 1
    for i, r in enumerate(near):
        shapes += [r, *rest[2 + own * i:2 + own * (i + 1)]]
    shapes += rest[2 + own * len(near):]
    k, nf, ns = map(int, a.shape.split(","))
    boards, asked = k * 11 + nf * 6 + ns, k * 11 + nf
    here = SingleDeviceSharding(chip)
    for blocks in map(int, a.blocks.split(",")):
        some = shapes[:2 + PER_BLOCK * blocks] + shapes[-12:]
        opened, say = wide_functions(some, 128, jnp.bfloat16)
        for portions in map(int, a.portions.split(",")):
            n, m = boards // portions, asked // portions

            def step(p, z, legal):
                w, back = jax.vjp(opened, p)

                def loss(w, x):
                    v, pol = say(w, *x, m)
                    return -(jax.nn.log_softmax(v, -1)[:, 0].sum() + jax.nn.log_softmax(pol, -1)[:, 0].sum())

                def one(g, x):
                    return jax.tree.map(lambda a, b: a + b.astype(a.dtype), g, jax.grad(loss)(w, x)), None
                g = jax.lax.scan(one, jax.tree.map(lambda x: jnp.zeros(x.shape, jnp.float32), w), (z.reshape(portions, n, *z.shape[1:]), legal.reshape(portions, m, -1)))[0]
                return [x - 1e-4 * y for x, y in zip(p, back(jax.tree.map(lambda x, y: x.astype(y.dtype), g, w))[0])]
            rows = [jax.ShapeDtypeStruct(x, "float32", sharding=here) for x in some]
            t = time.time()
            made = jax.jit(step).lower(rows, jax.ShapeDtypeStruct((boards, enc.N_TOKENS, 256), "bfloat16", sharding=here),
                                       jax.ShapeDtypeStruct((asked, enc.N_MOVES), "bool", sharding=here)).compile()
            print(f"compiled in {time.time() - t:.0f}s", flush=True)
            show(f"{blocks} blocks, {portions} portions", made, 1, boards, a.top)


# ------------------------------------------------------------------ measured on the devices themselves
def film(folder):
    """From now until jax.profiler.stop_trace() one device writes down what it does."""
    import jax
    how = jax.profiler.ProfileOptions()
    how.host_tracer_level, how.python_tracer_level = 2 if jax.devices()[0].platform == "cpu" else 0, 0
    if jax.devices()[0].platform == "tpu":
        how.advanced_configuration = {"tpu_num_chips_to_profile_per_task": 1}
    jax.profiler.start_trace(str(folder), profiler_options=how)


def own_time(events) -> list:
    """[(start, length, name)] -> [(time without what runs inside it, name)]: a loop's entry covers everything that is done in it."""
    out, stack = [], []
    for start, length, name in sorted(events, key=lambda e: (e[0], -e[1])):
        while stack and stack[-1][0] <= start:
            _, rest, who = stack.pop()
            out.append((rest, who))
        if stack:
            stack[-1][1] -= length
        stack.append([start + length, length, name])
    return out + [(rest, who) for _, rest, who in stack]


def measured(folder, top: int = 40) -> str:
    """What `film` recorded: how the time was spent."""
    from jax.profiler import ProfileData
    data, out = ProfileData.from_file(str(sorted(Path(folder).glob("**/*.xplane.pb"))[-1])), []
    for plane in data.planes:
        for line in plane.lines:
            events = [(e.start_ns, e.duration_ns, e.name) for e in line.events]
            if not events:
                continue
            whole = max(s + n for s, n, _ in events) - min(s for s, _, _ in events)
            out.append(f"{plane.name} / {line.name}: {len(events):,} entries over {whole / 1e6:,.1f} ms")
            if not any(x in line.name for x in ("Ops", "Stream", "XLA")) or "Module" in line.name:
                continue
            by, times = collections.Counter(), collections.Counter()
            for own, name in own_time(events):
                by[name] += own
                times[name] += 1
            kinds = collections.Counter()
            for name, own in by.items():
                kinds[re.sub(r"[.\d]+$", "", name.split(" = ")[0].lstrip("%"))[:60]] += own
            out += [f"    {n / 1e6:9.2f} ms {100 * n / whole:5.1f}%  {kind}" for kind, n in kinds.most_common(12)]
            out += [f"    {n / 1e6:9.2f} ms {times[name]:6d} times  {re.sub(chr(92) + '{[^{}]*' + chr(92) + '}', '', name)[:210]}" for name, n in by.most_common(top)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", default="", help="only read what `film` recorded in this folder")
    ap.add_argument("--shape", default="24,24,104", help="rows per chip and step: practice, families, singles")
    ap.add_argument("--portions", default="8", help="several: 1,4,8")
    ap.add_argument("--steps", type=int, default=8, help="steps in one call")
    ap.add_argument("--precision", default="mixed_bfloat16")
    ap.add_argument("--topology", default="v5e:2x4")
    ap.add_argument("--top", type=int, default=45)
    ap.add_argument("--narrow", action="store_true")
    ap.add_argument("--blocks", default="", help="only the wide network, with so many blocks (2,4)")
    ap.add_argument("--hlo", default="", help="write the compiled program there")
    a = ap.parse_args()
    if a.measured:
        return print(measured(a.measured))
    import jax
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from chessr import encoding as enc, paths
    from chessr.schooldata import KIDS
    from chessr.schoollearn import SchoolLearner
    chips = jax.devices() if a.topology == "here" else topologies.get_topology_desc(platform="tpu", topology_name=a.topology, chips_per_host_bounds=(2, 4, 1)).devices
    if a.blocks:
        return alone(a, chips[0])
    mesh = Mesh(np.array(chips), ("b",))
    start = next(f for f in (paths.RUNS / "wide/school.npz", paths.RUNS / "school/school.npz") if f.exists() and not (a.narrow and "wide" in str(f)))
    k, nf, ns = (int(x) * len(chips) for x in a.shape.split(","))
    rows = {"s_tokens": ((ns, 68), "uint8"), "s_move": ((ns,), "int16"), "s_value": ((ns,), "float32"), "s_flip": ((ns,), "bool"),
            "f_tokens": ((nf, 68), "uint8"), "f_legal": ((nf, 235), "uint8"), "f_moves": ((nf, KIDS), "int16"), "f_value": ((nf, 1 + KIDS), "float32"), "f_flip": ((nf,), "bool"),
            "p_tokens": ((k, 68), "uint8"), "p_moves": ((k, 12), "int16"), "p_value": ((k, 11), "float32"), "p_over": ((k, 11), "bool"), "p_best": ((k, 11), "int16"), "p_flip": ((k,), "bool")}
    for portions in map(int, a.portions.split(",")):
        L = SchoolLearner(paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner", start, paths.RUNS / "fair_rules/rules.npz", a.precision, wide=not a.narrow, portions=portions)
        L.m.mesh, L.m.n_dev = mesh, len(chips)                     # from here on it is a program for the TPU

        def like(x, spec=P()):
            return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=NamedSharding(mesh, spec))
        b = {c: jax.ShapeDtypeStruct((a.steps, *shape), dtype, sharding=NamedSharding(mesh, P(None, "b"))) for c, (shape, dtype) in rows.items()}
        rates = jax.ShapeDtypeStruct((a.steps,), "float32", sharding=NamedSharding(mesh, P()))
        t = time.time()
        low = L._several.lower(*jax.tree.map(like, (L.p, L.opt, L.m.fz)), b, rates)
        t1 = time.time()
        made = low.compile()
        print(f"traced in {t1 - t:.0f}s, compiled in {time.time() - t1:.0f}s", flush=True)
        if a.hlo:
            Path(a.hlo).write_text(made.as_text())
        show(f"{portions} portions", made, a.steps, k * 11 + nf * (1 + KIDS) + ns, a.top)
        del L, low, made


if __name__ == "__main__":
    main()
