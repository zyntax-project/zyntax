#!/usr/bin/env python3
"""Interleaved A/B of two zylua binaries over the Lua benchmark programs.

    ab_binaries.py --a PATH --b PATH --benchmarks DIR --out FILE
                   [--rounds N] [--empty-rounds N] [--pin CPUS] [--env K=V ...]

Each round runs both binaries once, in alternating order, so drift in the
machine's speed lands on both. A row reports wall time, CPU time and the
program's own `elapsed:` line, each as a median with its quartiles, the
median of the per-round ratios, and in how many rounds B was faster. The
output of the two binaries must match for a row to count. The JSON holds
every run and a description of the machine.
"""
import argparse
import hashlib
import json
import math
import os
import re
import resource
import statistics as st
import subprocess
import tempfile
import time


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def cpu_times():
    """Total, idle and stolen jiffies from /proc/stat."""
    v = list(map(int, read("/proc/stat").splitlines()[0].split()[1:]))
    return sum(v), v[3] + v[4], v[7] if len(v) > 7 else 0


def busy_over(seconds):
    t0, i0, _ = cpu_times()
    time.sleep(seconds)
    t1, i1, _ = cpu_times()
    return 100.0 * (1 - (i1 - i0) / max(1, t1 - t0))


def wait_quiet(limit):
    """True once three samples in a row show the machine under 15% busy."""
    end = time.time() + limit
    streak = 0
    while time.time() < end:
        if busy_over(2.0) < 15:
            streak += 1
            if streak >= 3:
                return True
        else:
            streak = 0
            time.sleep(5)
    return False


def describe():
    def field(name):
        for line in read("/proc/cpuinfo").splitlines():
            if line.startswith(name):
                return line.split(":", 1)[1].strip()
        return ""

    flags = set(field("flags").split())
    return {
        "cpu": field("model name"),
        "family": field("cpu family"),
        "model": field("model"),
        "stepping": field("stepping"),
        "online": os.cpu_count(),
        "features": sorted(
            f
            for f in flags
            if f in {"avx2", "bmi1", "bmi2", "fma", "lzcnt", "abm", "movbe", "avx512f",
                     "avx512bw", "avx512vl", "avx512_vnni", "avx_vnni", "amx_tile", "gfni"}
        ),
        "hypervisor": "hypervisor" in flags,
    }


class Runner:
    def __init__(self, bins, pin, env):
        self.bins = bins
        self.pin = pin
        self.env = env

    def run(self, which, script):
        argv = [self.bins[which], "run", script]
        if self.pin:
            argv = ["taskset", "-c", self.pin] + argv
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t = time.perf_counter()
        p = subprocess.run(argv, capture_output=True, env=self.env, stdin=subprocess.DEVNULL)
        wall = (time.perf_counter() - t) * 1000
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = ((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000
        out = p.stdout.decode("utf8", "replace")
        m = re.search(r"elapsed:\s*([0-9.eE+-]+)", out)
        elapsed = float(m.group(1)) * 1000 if m else None
        body = re.sub(r"elapsed:.*\n?", "", out)
        digest = hashlib.sha256(body.encode()).hexdigest()[:12]
        return wall, cpu, elapsed, digest, p.returncode


def quantile(xs, p):
    s = sorted(xs)
    return s[int(round((len(s) - 1) * p))]


def compare(a, b):
    ma, mb = st.median(a), st.median(b)
    paired = st.median([y / x for x, y in zip(a, b) if x > 0])
    return {
        "a": ma,
        "b": mb,
        "ratio": mb / ma,
        "paired": paired,
        "b_faster": sum(1 for x, y in zip(a, b) if y < x),
        "n": len(a),
        "a_iqr": [quantile(a, 0.25), quantile(a, 0.75)],
        "b_iqr": [quantile(b, 0.25), quantile(b, 0.75)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="the reference binary")
    ap.add_argument("--b", required=True, help="the binary under test")
    ap.add_argument("--label-a", default="base")
    ap.add_argument("--label-b", default="alt")
    ap.add_argument("--benchmarks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=31)
    ap.add_argument("--empty-rounds", type=int, default=101)
    ap.add_argument("--pin", default="", help="a taskset CPU list; none by default")
    ap.add_argument("--env", action="append", default=[], help="K=V given to both binaries")
    ap.add_argument("--quiet-seconds", type=int, default=180)
    args = ap.parse_args()

    env = dict(os.environ)
    for item in args.env:
        k, _, v = item.partition("=")
        env[k] = v
    runner = Runner({"a": args.a, "b": args.b}, args.pin, env)

    quiet = wait_quiet(args.quiet_seconds)
    meta = describe()
    meta.update(
        {
            "label_a": args.label_a,
            "label_b": args.label_b,
            "env": args.env,
            "pin": args.pin,
            "quiet_gate": quiet,
            "load_start": read("/proc/loadavg").split()[0],
        }
    )
    print(f"cpu: {meta['cpu']} (family {meta['family']} model {meta['model']})")
    print(f"quiet gate: {'passed' if quiet else 'not reached, measuring anyway'}, load {meta['load_start']}")

    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "empty.lua")
        open(empty, "w").close()
        rows = [("(empty file)", empty, args.empty_rounds)] + [
            (f[:-4], os.path.join(args.benchmarks, f), args.rounds)
            for f in sorted(os.listdir(args.benchmarks))
            if f.endswith(".lua")
        ]
        result, raw, wall_ratios = {}, {}, []
        for name, script, rounds in rows:
            warm_a, warm_b = runner.run("a", script), runner.run("b", script)
            same = warm_a[3] == warm_b[3] and warm_a[4] == 0 and warm_b[4] == 0
            t0, i0, s0 = cpu_times()
            runs = {"a": [], "b": []}
            for r in range(rounds):
                order = ("a", "b") if r % 2 == 0 else ("b", "a")
                got = {w: runner.run(w, script) for w in order}
                for w in order:
                    runs[w].append(got[w])
            t1, i1, s1 = cpu_times()
            busy = 100.0 * (1 - (i1 - i0) / max(1, t1 - t0))
            steal = 100.0 * (s1 - s0) / max(1, t1 - t0)
            raw[name] = {w: [list(x[:3]) for x in runs[w]] for w in runs}
            row = {"output_same": same, "rounds": rounds, "busy_pct": busy, "steal_pct": steal}
            print(f"{name:<18} output_same={same} rounds={rounds} busy={busy:4.1f}% steal={steal:4.2f}%", flush=True)
            for label, idx in (("wall", 0), ("cpu", 1), ("elapsed", 2)):
                a = [x[idx] for x in runs["a"] if x[idx] is not None]
                b = [x[idx] for x in runs["b"] if x[idx] is not None]
                if len(a) < 5 or len(b) < 5:
                    continue
                c = compare(a, b)
                row[label] = c
                print(
                    f"   {label:<8} {args.label_a} {c['a']:8.2f} [{c['a_iqr'][0]:7.2f}-{c['a_iqr'][1]:7.2f}]"
                    f"  {args.label_b} {c['b']:8.2f} [{c['b_iqr'][0]:7.2f}-{c['b_iqr'][1]:7.2f}]"
                    f"  ratio {c['ratio']:5.3f} paired {c['paired']:5.3f}  {args.label_b} faster {c['b_faster']}/{c['n']}",
                    flush=True,
                )
                if label == "wall" and name != "(empty file)" and same:
                    wall_ratios.append(c["ratio"])
            result[name] = row

    geomean = math.exp(sum(map(math.log, wall_ratios)) / len(wall_ratios)) if wall_ratios else None
    if geomean is not None:
        print(f"geometric mean of {args.label_b}/{args.label_a} wall over {len(wall_ratios)} rows: {geomean:.3f}")
    meta["load_end"] = read("/proc/loadavg").split()[0]
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "rows": result, "geomean_wall": geomean, "raw": raw}, f)


if __name__ == "__main__":
    main()
