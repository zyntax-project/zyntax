#!/usr/bin/env python3
"""Interleaved A/B of two builds of a language binary over its benchmarks.

    ab_binaries.py --a PATH --b PATH --benchmarks DIR --out FILE
                   [--suite lua|python] [--rounds N] [--empty-rounds N]
                   [--only a,b] [--iterations N] [--slow-ms MS --slow-rounds N]
                   [--pin CPUS] [--env K=V ...] [--env-b K=V ...]

Each round runs both binaries once, in alternating order, so drift in the
machine's speed lands on both. A row reports wall time, CPU time and the
program's own time, each as a median with its quartiles, the median of the
per-round ratios, and in how many rounds B was faster. The JSON holds
every run and a description of the machine.

The lua suite runs every .lua file in DIR as `BIN run FILE`; the program's
own time is its `elapsed:` line and the output of the two binaries must
match for a row to count.

The python suite runs the kernels of the speed-center suite in DIR (its
run.py names them) as `BIN run KERNEL -n N`, each from a freshly staged
directory, so the whole process is timed, compile included. The program's
own time is the mean of the iteration times the kernel prints. A kernel
prints times, not answers, so a row counts when the check beside it prints
the same on both binaries and on CPython.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import resource
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def cpu_times():
    """Total, idle and stolen jiffies from /proc/stat; zeros where it is absent."""
    lines = read("/proc/stat").splitlines()
    if not lines:
        return 0, 0, 0
    v = list(map(int, lines[0].split()[1:]))
    return sum(v), v[3] + v[4], v[7] if len(v) > 7 else 0


def load_average():
    """The one-minute load average; empty where /proc/loadavg is absent."""
    fields = read("/proc/loadavg").split()
    return fields[0] if fields else ""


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
    def __init__(self, bins, pin, env, env_b=None):
        self.bins = bins
        self.pin = pin
        self.env = env
        self.env_b = env_b or {}

    def env_of(self, which):
        """The environment of one binary: the shared one, and for B its own."""
        return dict(self.env, **self.env_b) if which == "b" else self.env

    def run(self, which, script):
        argv = [self.bins[which], "run", script]
        if self.pin:
            argv = ["taskset", "-c", self.pin] + argv
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t = time.perf_counter()
        p = subprocess.run(argv, capture_output=True, env=self.env_of(which), stdin=subprocess.DEVNULL)
        wall = (time.perf_counter() - t) * 1000
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = ((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000
        out = p.stdout.decode("utf8", "replace")
        m = re.search(r"elapsed:\s*([0-9.eE+-]+)", out)
        elapsed = float(m.group(1)) * 1000 if m else None
        body = re.sub(r"elapsed:.*\n?", "", out)
        digest = hashlib.sha256(body.encode()).hexdigest()[:12]
        return wall, cpu, elapsed, digest, p.returncode

    def same(self, script, a, b):
        """Whether the first runs of the two binaries agree: the same
        output, and both exited cleanly."""
        return a[3] == b[3] and a[4] == 0 and b[4] == 0


class PythonRunner(Runner):
    """The speed-center kernels, which run.py in the benchmarks directory
    names: a row is a dict with the kernel, its arguments and the files it
    imports, or an empty program."""

    def __init__(self, bins, pin, env, speed, iterations, python, timeout, env_b=None):
        super().__init__(bins, pin, env, env_b)
        self.speed = speed
        self.iterations = iterations
        self.python = python
        self.timeout = timeout

    def run(self, which, row):
        staged = None
        argv = [self.bins[which], "run"]
        env = dict(self.env_of(which))
        if row.get("empty"):
            argv.append(row["script"])
        else:
            staged = self.speed.stage(row["kernel"], row["files"], True)
            argv += [os.path.join(staged, row["kernel"]), "-n", str(self.iterations)] + row["extra"]
            env.update(row["env"])
        if self.pin:
            argv = ["taskset", "-c", self.pin] + argv
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t = time.perf_counter()
        p = subprocess.run(argv, capture_output=True, env=env, stdin=subprocess.DEVNULL, cwd=staged)
        wall = (time.perf_counter() - t) * 1000
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = ((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000
        if staged:
            shutil.rmtree(staged, ignore_errors=True)
        times = []
        for line in p.stdout.decode("utf8", "replace").splitlines():
            try:
                times.append(float(line))
            except ValueError:
                pass
        elapsed = st.fmean(times) * 1000 if len(times) == self.iterations else None
        return wall, cpu, elapsed, "", p.returncode

    def same(self, row, a, b):
        if a[4] != 0 or b[4] != 0:
            return False
        if row.get("empty"):
            return True
        saved = dict(os.environ)
        os.environ.update(self.env)
        os.environ.update(row["env"])
        try:
            got = [
                self.speed.check([self.bins[w], "run"], self.python, row["kernel"], row["files"], row["name"], self.timeout)
                for w in ("a", "b")
            ]
        finally:
            os.environ.clear()
            os.environ.update(saved)
        # No check beside the kernel: the exit codes are all there is.
        if got[0] is None or got[1] is None:
            return True
        return got[0][0] == got[1][0] == got[0][1]


def load_speed(benchmarks):
    # Importing run.py must not leave bytecode in the benchmarks directory.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("speed_run", os.path.join(benchmarks, "run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    ap.add_argument("--suite", choices=("lua", "python"), default="lua")
    ap.add_argument("--only", default="", help="comma-separated row names; all by default")
    ap.add_argument("--iterations", type=int, default=1, help="python suite: the -n of each kernel")
    ap.add_argument("--python", default="", help="python suite: the CPython the checks compare with")
    ap.add_argument("--timeout", type=float, default=600.0, help="python suite: seconds per check")
    ap.add_argument("--rounds", type=int, default=31)
    ap.add_argument("--slow-ms", type=float, default=0.0, help="a row whose first run takes longer gets --slow-rounds; 0 for none")
    ap.add_argument("--slow-rounds", type=int, default=11)
    ap.add_argument("--empty-rounds", type=int, default=101)
    ap.add_argument("--pin", default="", help="a taskset CPU list; none by default")
    ap.add_argument("--env", action="append", default=[], help="K=V given to both binaries")
    ap.add_argument("--env-b", action="append", default=[], help="K=V given to binary B only")
    ap.add_argument("--quiet-seconds", type=int, default=180)
    args = ap.parse_args()

    env = dict(os.environ)
    for item in args.env:
        k, _, v = item.partition("=")
        env[k] = v
    env_b = {}
    for item in args.env_b:
        k, _, v = item.partition("=")
        env_b[k] = v
    # The python suite runs from a staged directory, so a relative path
    # would not resolve there.
    bins = {"a": os.path.abspath(args.a), "b": os.path.abspath(args.b)}
    only = [n for n in args.only.split(",") if n]
    if args.suite == "python":
        speed = load_speed(args.benchmarks)
        python = args.python or shutil.which("python3") or sys.executable
        runner = PythonRunner(bins, args.pin, env, speed, args.iterations, python, args.timeout, env_b)
    else:
        runner = Runner(bins, args.pin, env, env_b)

    quiet = wait_quiet(args.quiet_seconds)
    meta = describe()
    meta.update(
        {
            "label_a": args.label_a,
            "label_b": args.label_b,
            "suite": args.suite,
            "iterations": args.iterations if args.suite == "python" else None,
            "env": args.env,
            "env_b": args.env_b,
            "pin": args.pin,
            "quiet_gate": quiet,
            "load_start": load_average(),
        }
    )
    print(f"cpu: {meta['cpu']} (family {meta['family']} model {meta['model']})")
    print(f"quiet gate: {'passed' if quiet else 'not reached, measuring anyway'}, load {meta['load_start']}")

    with tempfile.TemporaryDirectory() as tmp:
        if args.suite == "python":
            empty = os.path.join(tmp, "empty.py")
            open(empty, "w").close()
            rows = [("(empty file)", {"empty": True, "script": empty}, args.empty_rounds)]
            for name, (kernel, extra, _, files) in speed.SUITE.items():
                if name in speed.UNMET or (only and name not in only):
                    continue
                env_row = {"ZYPY_BIGINT": "1"} if name in speed.BIGINT else {}
                rows.append((name, {"name": name, "kernel": kernel, "extra": extra, "files": files, "env": env_row}, args.rounds))
        else:
            empty = os.path.join(tmp, "empty.lua")
            open(empty, "w").close()
            rows = [("(empty file)", empty, args.empty_rounds)] + [
                (f[:-4], os.path.join(args.benchmarks, f), args.rounds)
                for f in sorted(os.listdir(args.benchmarks))
                if f.endswith(".lua") and (not only or f[:-4] in only)
            ]
        result, raw, wall_ratios = {}, {}, []
        for name, script, rounds in rows:
            warm_a, warm_b = runner.run("a", script), runner.run("b", script)
            same = runner.same(script, warm_a, warm_b)
            if args.slow_ms and name != "(empty file)" and max(warm_a[0], warm_b[0]) > args.slow_ms:
                rounds = args.slow_rounds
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
    meta["load_end"] = load_average()
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "rows": result, "geomean_wall": geomean, "raw": raw}, f)


if __name__ == "__main__":
    main()
