"""Where does the time of a dream go on the graphics cards? (docs/IMAGINATION.md, "What the cards do with their time")

    python scripts/where_time_goes.py --judge data/runs/school/school.npz --wide data/runs/wide/school.npz --think configs/second.json --precision mixed_float16

A network four times as large makes a dream only a tenth slower, so most of the time goes into something else. Three ways to find out what:

1. the parts of the player one by one, each compiled alone: microseconds a board
2. the whole dream, and one that thinks on, as in a match: positions and boards a second
3. the same under JAX's profiler: how long the cards have nothing to do, which kernels take most of the time, and the place in the program that each of them comes from

XLA sends many kernels to a card in one bundle, and then the profiler sees only the bundle. --kernels switches that off and looks at the judges alone and at thinking on, kernel by kernel; those that differ only in the
number of their block are counted together.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402


def sources(text: str) -> dict:
    """A compiled program -> for each of its instructions the kind, the place in our program it comes from and the shape of its result."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(?:ROOT )?%?([\w.\-]+) = ", line)
        if m:
            kind, place = re.search(r"[\s)}]([a-z][\w\-]*)\(", line), re.search(r'op_name="([^"]*)"', line)
            shape = re.match(r"\s*(?:ROOT )?%?[\w.\-]+ = (\(.*?\)|\S+)", line)
            out[m[1]] = (kind[1] if kind else "?", place[1] if place else "", shape[1])
    return out


def events(folder) -> dict:
    """What the profiler saw: for every stream of a graphics card (without one: every thread that ran compiled instructions) its kernels as (name, start, length) in nanoseconds."""
    from jax.profiler import ProfileData
    out, other = {}, {}
    for f in sorted(Path(folder).rglob("*.xplane.pb")):
        for plane in ProfileData.from_file(str(f)).planes:
            card = plane.name.startswith("/device:")
            for k, line in enumerate(plane.lines):
                if card and not line.name.startswith("Stream"):
                    continue
                got = []
                for e in line.events:
                    op = next((v for n, v in e.stats if n == "hlo_op"), None)
                    if card or op is not None and not str(op).startswith("while"):            # a loop is not a kernel, and its kernels are there by themselves
                        got.append((str(op or e.name), e.start_ns, e.duration_ns))
                if got:
                    (out if card else other)[f"{plane.name} {line.name} {k}"] = got
    return out or other


def busy(kernels) -> float:
    """Nanoseconds in which at least one of them runs."""
    total, end = 0.0, -np.inf
    for s, d in sorted((s, d) for _, s, d in kernels):
        total += max(0.0, s + d - max(end, s))
        end = max(end, s + d)
    return total


def alike(streams: dict, known: dict, boards: int, top: int = 45) -> list:
    """Prints the kernels, those of all blocks of a network together that do the same: their share, how many there are, microseconds a board and card (boards: on each card). -> the rows."""
    took, often, cards = collections.Counter(), collections.Counter(), {name.split(" ")[0] for name in streams}
    for got in streams.values():
        for n, _, d in got:
            kind, place, shape = known.get(n, ("?", n, ""))
            key = kind, re.sub(r"(?<=[a-zA-Z])_?\d+", "", "/".join(place.split("/")[1:])), re.sub(r"\{[^}]*\}", "", shape)
            took[key] += d
            often[key] += 1
    total = sum(took.values())
    rows = [(d / total, often[k] / len(cards), d / 1e3 / boards / len(cards), *k) for k, d in took.most_common(top)]
    for share, many, us, kind, place, shape in rows:
        print(f"    {100 * share:5.1f}%  {many:6.0f} times {us:7.2f} us a board  {kind[:12]:12s} {shape[:58]:58s} {place[-120:]}", flush=True)
    return rows


def account(streams: dict, known: dict, wall: float, top: int = 30):
    """Prints who took the time. wall: seconds the profiled calls took."""
    cards = collections.defaultdict(list)
    for name, got in streams.items():
        cards[name.split(" ")[0]] += got
    for card, got in cards.items():
        print(f"  {card}: works {busy(got) / 1e9:.2f} s of {wall:.2f} s, {len(got):,} kernels", flush=True)
    every = [e for got in cards.values() for e in got]
    total = sum(d for *_, d in every)
    if not total:
        return
    by_name, by_kind, by_place = (collections.Counter() for _ in range(3))
    often = collections.Counter(n for n, *_ in every)
    for n, _, d in every:
        kind, place, _ = known.get(n, ("?", "", ""))
        parts = [x for x in place.split("/") if x]
        by_name[n] += d
        by_kind[f"{kind}, {parts[-1] if parts else '?'}"] += d
        by_place["/".join(parts[1:-1][:4]) or "?"] += d
    for what, x in (("by kind of instruction and the operation it ends with", by_kind), ("by place", by_place)):
        print(f"  {what}: " + "; ".join(f"{100 * d / total:.0f}% {n}" for n, d in x.most_common(14)), flush=True)
    for n, d in by_name.most_common(top):
        kind, place, _ = known.get(n, ("?", "", ""))
        print(f"    {100 * d / total:5.1f}%  {often[n]:5d} times {d / often[n] / 1e3:9.0f} us  {n[:44]:44s} {kind[:14]:14s} {place[-150:]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--judge", default=str(paths.RUNS / "school/school.npz"))
    ap.add_argument("--wide", help="the same once more with this wide judge")
    ap.add_argument("--think", help="also a dream that thinks on by the rule in this file")
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=128, help="positions at once")
    ap.add_argument("--boards", default="512,3072", help="boards at once, for the parts alone")
    ap.add_argument("--times", type=int, default=6)
    ap.add_argument("--skip-parts", action="store_true")
    ap.add_argument("--kernels", action="store_true", help="the judges alone and a dream that thinks on, every kernel by itself")
    a = ap.parse_args()
    if a.kernels:                                                                          # before JAX is there
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer="
    import jax
    import jax.numpy as jnp

    from chessr import encoding as enc
    from chessr.dreamlearn import DreamLearner
    from chessr.fastwide import wide_functions
    from chessr.imagine import judge_arrays
    from chessr.thinking import read_rule
    from test_fair import load
    _, _, _, t, l, _ = load(a.check, max(a.n, 64))
    print(f"{jax.devices()}, jax {jax.__version__}", flush=True)

    def player(judge, think=None, eyes=False):
        return DreamLearner(a.base, a.imagination, a.precision, valuer=judge, replies=3, answers=3, rules=a.rules, lead=True, think=think, eyes=eyes)

    def compiled(m, f, same, *args):
        """-> the program for these arguments, the arguments where it wants them, how long compiling took."""
        args = [jax.device_put(x, m.same) for x in args[:same]] + [jax.device_put(x, m.spread) for x in args[same:]]
        s = time.time()
        made = jax.jit(m.mapped(f, same, len(args) - same)).lower(*args).compile()
        return made, args, time.time() - s

    def timed(made, args, times=a.times):
        jax.block_until_ready(made(*args))
        out = []
        for _ in range(times):
            s = time.perf_counter()
            jax.block_until_ready(made(*args))
            out.append(time.perf_counter() - s)
        return float(np.median(out))
    small, rng = a.precision.startswith("mixed"), np.random.default_rng(0)
    half = {"mixed_float16": jnp.float16, "mixed_bfloat16": jnp.bfloat16}.get(a.precision, jnp.float32)

    def seen(made, args):
        """What the profiler sees in one call, and how long that took."""
        with tempfile.TemporaryDirectory() as tmp:
            s = time.perf_counter()
            with jax.profiler.trace(tmp):
                jax.block_until_ready(made(*args))
            return events(tmp), time.perf_counter() - s
    if a.kernels:
        B, many = int(a.boards.split(",")[-1]), len(jax.devices())
        z, may = rng.normal(size=(B, 68, 256)).astype(np.float32), (rng.random((B, enc.N_MOVES)) < 0.02).astype(np.float32)
        for name, judge in (("the judge that leads", a.judge), ("the wide judge", a.wide)):
            if judge:
                m = player(judge)
                made, args, took = compiled(m, lambda fz, z, may: {k: v for k, v in m.net(fz, "valuer", [z.astype(half) if small else z, may]).items() if k != "feat"}, 1, m.fz, z, may)
                s = timed(made, args)
                print(f"{name}: {B} boards in {1e3 * s:.1f} ms, {1e6 * s / B * many:.1f} us a board and card; compiled in {took:.0f} s", flush=True)
                alike(seen(made, args)[0], sources(made.as_text()), B / many)
        m = player(a.judge, read_rule(a.think))

        def dream(tv, fz, tokens, legal, twice):
            x = m.tree(tv, fz, tokens, legal, twice, count=True)
            return x["move"], x["boards"]
        made, args, took = compiled(m, dream, 2, m.tv, m.fz, t[:a.n], l[:a.n], np.zeros((a.n, 8, 2), np.uint32))
        s, boards = timed(made, args, 3), np.asarray(made(*args)[1]).sum()
        print(f"thinking on: {a.n} positions in {s:.2f} s, {1e6 * s / boards * many:.1f} us a board and card; compiled in {took:.0f} s", flush=True)
        alike(seen(made, args)[0], sources(made.as_text()), boards / many, 70)
        print(json.dumps({"done": True}), flush=True)
        return
    m = player(a.judge, eyes=True)
    if not a.skip_parts:
        w = player(a.wide) if a.wide else None
        print("1. one part alone, microseconds a board on all cards together", flush=True)
        for B in map(int, a.boards.split(",")):
            tokens, mv = t[rng.integers(0, len(t), B)], rng.integers(0, 1800, B).astype(np.int32)
            z = np.asarray(rng.normal(size=(B, 68, 256)), np.float32)
            may = (rng.random((B, enc.N_MOVES)) < 0.02).astype(np.float32)
            some = np.zeros((B, 8, 2), np.uint32)

            def cut(z):
                return z.astype(half) if small else z
            parts = {
                "encode": (m, lambda fz, x: m.net(fz, "encode", x.astype(jnp.int32)), tokens),
                "step": (m, lambda fz, z, mv: m.net(fz, "step", [cut(z), mv]), z, mv),
                "read": (m, lambda fz, z: m.net(fz, "read", cut(z)), z),
                "check": (m, lambda fz, z: m.net(fz, "check", cut(z)), z),
                "rules": (m, lambda fz, z: m.net(fz, "rules", cut(z)), z),
                "the judge that leads": (m, lambda fz, z, may: {k: v for k, v in m.net(fz, "valuer", [cut(z), may]).items() if k != "feat"}, z, may),
                "the first judge": (m, lambda fz, z, may: m.judge_net.stateless_call(m.tv, [], [cut(z), may])[0], z, may),
                "six likeliest of all moves": (m, lambda fz, may: jax.lax.top_k(may, 6), may),
                "a whole picture": (m, lambda fz, z, mv, some: m.picture(m.tv, fz, cut(z), mv, some, True)[1:], z, mv, some)}
            if w:
                parts |= {"the wide judge": (w, lambda fz, z, may: {k: v for k, v in w.net(fz, "valuer", [cut(z), may]).items() if k != "feat"}, z, may),
                          "a whole picture, wide": (w, lambda fz, z, mv, some: w.picture(w.tv, fz, cut(z), mv, some, True)[1:], z, mv, some)}
                net = w.valuer_net
                opened, say = wide_functions([v.shape for v in net.variables], net.get_layer("policy_head").by, half)
                given = jax.device_put(judge_arrays(net, a.wide), w.same)
                parts["the wide judge, as written for the TPU"] = (w, lambda fz, z, may: say(opened(given), cut(z), may), z, may)
            for name, (who, f, *args) in parts.items():
                made, args, took = compiled(who, f, 1, who.fz, *args)
                s = timed(made, args)
                print(f"  {B:5d} boards  {name:40s} {1e6 * s / B:8.1f}   {B / s:9,.0f} boards a second   (compiled in {took:.0f} s)", flush=True)
        del w
    print("2. and 3. as in a match", flush=True)
    for name, judge, think, eyes in (("a dream, with the first judge's eyes", a.judge, None, True), ("a dream by the rule", a.judge, None, False), ("thinking on", a.judge, a.think, False),
                                     ("thinking on with the wide judge", a.wide, a.think, False)):
        if not judge or "thinking" in name and not think:
            continue
        m = player(judge, read_rule(think) if think else None, eyes)

        def choose(tv, fz, tokens, legal, twice):
            x = m.tree(tv, fz, tokens, legal, twice, count=True)
            return x["q"], x["move"], x["boards"]
        made, args, took = compiled(m, choose, 2, m.tv, m.fz, t[:a.n], l[:a.n], np.zeros((a.n, 8, 2), np.uint32))
        s, many = timed(made, args, 3), np.asarray(made(*args)[2])
        print(f"  {name}: {a.n} positions in {s:.2f} s, {a.n / s:.1f} a second, {many.sum() / s:,.0f} boards a second ({many.mean():.0f} each); compiled in {took:.0f} s", flush=True)
        what, wall = seen(made, args)
        account(what, sources(made.as_text()), wall)
    print(json.dumps({"done": True}), flush=True)


if __name__ == "__main__":
    main()
