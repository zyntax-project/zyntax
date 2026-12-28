#!/usr/bin/env python3
"""Measure the fixed cost of a language binary on this machine.

    startup_probe.py --suite zylua|zypy --bin PATH --out FILE
                     [--runs N] [--traced-runs N] [--only a,b] [--env K=V ...]

Two floors and one split per benchmark row:

* usage exit: the binary started with no arguments. It exits before it
  builds a runtime, so this is process launch alone.
* empty file: the binary run on an empty program, timed over many runs.
* per row: the benchmark run with ZYNTAX_TRACE_LOWER_PHASES=1, one
  iteration for zypy, so the first iteration's compile is in the split.
  The trace lines of each run are kept as written; the laps that carry a
  duration are also summed per name.

The floors run without tracing and alternate, so a drift in the machine
lands on both. A traced run pays for its trace output, so its wall time is
not the row's wall time; the benchmark artifact has that. The JSON holds
every run and a description of the machine.
"""
import argparse
import json
import os
import platform
import re
import resource
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LUA_DIR = os.path.join(ROOT, "crates", "zyntax_lua", "benchmarks")
SPEED = os.path.join(ROOT, "crates", "zyntax_python", "benchmarks", "speed")

# `[ZYLUA] compile      3.40 ms`, `[ZYPY] run  12.00 ms`, `[PY-FRONT] parse  1.20 ms`
LAP = re.compile(r"^\[(ZYLUA|ZYPY|PY-FRONT)\]\s+(.+?)\s+([0-9]+(?:\.[0-9]+)?) ms")
# `[LOWER-PROGRAM]      7.10 ms reached lua$chunk`
LOWER = re.compile(r"^\[LOWER-PROGRAM\]\s+([0-9]+(?:\.[0-9]+)?) ms (.+)$")
MAX_LINES = 250
MAX_LINE = 200


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def steal_jiffies():
    """(total, stolen) jiffies since boot; zeros where /proc/stat is absent."""
    line = read("/proc/stat").splitlines()[:1]
    if not line:
        return 0, 0
    v = list(map(int, line[0].split()[1:]))
    return sum(v), v[7] if len(v) > 7 else 0


def describe(binary, env):
    cpu = ""
    if sys.platform == "darwin":
        cpu = sh("sysctl -n machdep.cpu.brand_string")
    else:
        for line in read("/proc/cpuinfo").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break

    def lscpu(key):
        return sh(f"LC_ALL=C lscpu | awk -F: -v k='{key}' '$1==k {{sub(/^ +/,\"\",$2); print $2; exit}}'")

    meta = {
        "cpu": cpu,
        "os": sys.platform,
        "arch": platform.machine(),
        "online": os.cpu_count(),
        "threads_per_core": lscpu("Thread(s) per core"),
        "hypervisor": lscpu("Hypervisor vendor"),
        "commit": (os.environ.get("GITHUB_SHA") or "")[:8],
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary_bytes": os.path.getsize(binary),
    }
    done = subprocess.run([binary, "backend"], capture_output=True, text=True, env=env)
    meta["backend"] = done.stdout.strip() if done.returncode == 0 else ""
    return meta


def launch(argv, env, cwd=None, timeout=300):
    """One run: wall ms, CPU ms of the child, exit code, stderr text."""
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter()
    try:
        p = subprocess.run(argv, capture_output=True, env=env, cwd=cwd,
                           stdin=subprocess.DEVNULL, timeout=timeout)
        code, err = p.returncode, p.stderr.decode("utf8", "replace")
    except subprocess.TimeoutExpired:
        code, err = -1, "timeout"
    wall = (time.perf_counter() - t) * 1000
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = ((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000
    return wall, cpu, code, err


def quantile(xs, p):
    s = sorted(xs)
    return s[int(round((len(s) - 1) * p))]


def stats(xs):
    return {"median": st.median(xs), "min": min(xs), "p25": quantile(xs, 0.25),
            "p75": quantile(xs, 0.75), "p90": quantile(xs, 0.9), "n": len(xs)}


def parse_trace(stderr):
    """Trace lines as written, and the durations summed per phase name."""
    lines, phases = [], {}
    for line in stderr.splitlines():
        if not line.startswith("["):
            continue
        if len(lines) < MAX_LINES:
            lines.append(line[:MAX_LINE])
        m = LAP.match(line)
        if m:
            name = m.group(2).strip()
            if not name.startswith("clock at"):
                key = f"{m.group(1)}:{name}"
                phases[key] = phases.get(key, 0.0) + float(m.group(3))
            continue
        m = LOWER.match(line)
        if m:
            key = f"LOWER-PROGRAM:{m.group(2).strip()}"
            phases[key] = phases.get(key, 0.0) + float(m.group(1))
    return lines, phases


def rows_for(suite, only):
    """(name, argv after the binary, cwd, extra env) for each benchmark row."""
    rows = []
    if suite == "zylua":
        names = sorted(f[:-4] for f in os.listdir(LUA_DIR) if f.endswith(".lua"))
        for n in names:
            rows.append((n, ["run", os.path.join(LUA_DIR, n + ".lua")], LUA_DIR, {}))
    else:
        sys.path.insert(0, SPEED)
        import run as speed  # noqa: E402

        for n, (script, extra, _scale, files) in speed.SUITE.items():
            d = speed.stage(script, files, True)
            env = {"ZYPY_BIGINT": "1"} if n in speed.BIGINT else {}
            rows.append((n, ["run", os.path.join(d, script), "-n", "1"] + extra, d, env))
    if only:
        wanted = set(only.split(","))
        rows = [r for r in rows if r[0] in wanted]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["zylua", "zypy"], required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=101, help="runs of each floor")
    ap.add_argument("--traced-runs", type=int, default=3, help="traced runs of each row")
    ap.add_argument("--only", default="")
    ap.add_argument("--env", action="append", default=[], help="K=V given to every run")
    args = ap.parse_args()

    binary = os.path.abspath(args.bin)
    env = dict(os.environ)
    for item in args.env:
        k, _, v = item.partition("=")
        env[k] = v
    meta = describe(binary, env)
    meta["suite"] = args.suite
    meta["env"] = args.env
    print(f"cpu: {meta['cpu']}  threads/core {meta['threads_per_core']}  hypervisor {meta['hypervisor']}  backend {meta['backend']}")
    total0, steal0 = steal_jiffies()

    with tempfile.TemporaryDirectory() as tmp:
        ext = ".lua" if args.suite == "zylua" else ".py"
        empty = os.path.join(tmp, "empty" + ext)
        open(empty, "w").close()
        floors = {"usage": [], "empty": []}
        argvs = {"usage": [binary], "empty": [binary, "run", empty]}
        for which in floors:
            launch(argvs[which], env)  # warm the page cache
        for r in range(args.runs):
            order = ("usage", "empty") if r % 2 == 0 else ("empty", "usage")
            for which in order:
                wall, cpu, _code, _err = launch(argvs[which], env)
                floors[which].append((wall, cpu))
        floor_stats = {w: {"wall": stats([x[0] for x in v]), "cpu": stats([x[1] for x in v])}
                       for w, v in floors.items()}
        for w, label in (("usage", "usage exit"), ("empty", "empty file")):
            s = floor_stats[w]["wall"]
            print(f"floor {label:<11} wall median {s['median']:7.2f} ms  min {s['min']:7.2f}  "
                  f"p25-p75 {s['p25']:6.2f}-{s['p75']:6.2f}  cpu median {floor_stats[w]['cpu']['median']:7.2f}  n={s['n']}", flush=True)

        traced_env = dict(env, ZYNTAX_TRACE_LOWER_PHASES="1", ZYNTAX_TRACE_INSTALLS="1")
        rows = {}
        plan = rows_for(args.suite, args.only)
        for name, argv, cwd, extra in plan:
            runs = []
            for i in range(args.traced_runs):
                wall, cpu, code, err = launch([binary] + argv, dict(traced_env, **extra), cwd=cwd, timeout=600)
                lines, phases = parse_trace(err)
                run = {"wall_ms": wall, "cpu_ms": cpu, "exit": code, "phases": phases, "lines": lines}
                if code != 0:
                    tail = [x for x in err.splitlines() if x.strip() and not x.startswith("[")][-1:]
                    run["error"] = tail[0][:MAX_LINE] if tail else f"exit {code}"
                runs.append(run)
                if wall > 2000:  # a long row has nothing more to say about start-up
                    break
            ok = [r for r in runs if r["exit"] == 0]
            keys = sorted({k for r in ok for k in r["phases"]})
            summary = {k: st.median([r["phases"][k] for r in ok if k in r["phases"]]) for k in keys}
            rows[name] = {"wall_ms": st.median([r["wall_ms"] for r in ok]) if ok else None,
                          "phases_median": summary, "runs": runs}
            laps = {k: v for k, v in summary.items() if k.split(":")[0] in ("ZYLUA", "ZYPY", "PY-FRONT")}
            text = "  ".join(
                f"{'front/' if k.startswith('PY-FRONT') else ''}{k.split(':', 1)[1]} {v:.1f}"
                for k, v in laps.items())
            wall_text = f"{rows[name]['wall_ms']:8.1f}" if ok else "  failed"
            print(f"row {name:<22} wall {wall_text} ms  {text}", flush=True)

    if args.suite == "zypy":
        for _name, _argv, cwd, _extra in plan:
            shutil.rmtree(cwd, ignore_errors=True)
    total1, steal1 = steal_jiffies()
    meta["steal_pct"] = 100.0 * (steal1 - steal0) / max(1, total1 - total0)
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "floors": floor_stats, "rows": rows}, f)


if __name__ == "__main__":
    main()
