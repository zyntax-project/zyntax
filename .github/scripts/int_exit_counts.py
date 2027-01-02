#!/usr/bin/env python3
"""Exits of each speed-suite program: overflow arms, pending arms, values
carried and arms refused, summed over the functions compiled in one run."""
import collections
import importlib.util
import os
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
path = "crates/zyntax_python/benchmarks/speed/run.py"
spec = importlib.util.spec_from_file_location("speed_run", path)
speed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(speed)
zypy = os.path.abspath(sys.argv[1])
line = re.compile(r"\[int_exit\] (.*): (\d+) overflow, (\d+) pending, (\d+) calls, (\d+) live values, (\d+) refused")
print(f"{'program':24}{'functions':>10}{'overflow':>10}{'pending':>10}{'calls':>10}{'live':>10}{'refused':>10}")
why = {}
for name, (kernel, extra, _, files) in speed.SUITE.items():
    d = speed.stage(kernel, files, True)
    env = dict(os.environ, ZYPY_LLVM="1", ZYNTAX_TRACE_INT_EXIT="1")
    if name in speed.BIGINT:
        env["ZYPY_BIGINT"] = "1"
    p = subprocess.run([zypy, "run", os.path.join(d, kernel), "-n", "1"] + extra, cwd=d, env=env, capture_output=True, text=True)
    shutil.rmtree(d, ignore_errors=True)
    rows = [[int(x) for x in m.groups()[1:]] for m in map(line.match, p.stderr.splitlines()) if m]
    sums = [sum(c) for c in zip(*rows)] or [0] * 5
    print(f"{name:24}{len(rows):>10}" + "".join(f"{s:>10}" for s in sums) + (f"   exit {p.returncode}" if p.returncode else ""))
    after = collections.Counter(l[19:] for l in p.stderr.splitlines() if l.startswith("[int_exit] follows "))
    print("    after", dict(after.most_common(14)))
    for l in p.stderr.splitlines():
        if l.startswith("[int_exit]") and "refused" in l and not line.match(l):
            why[name + " " + l] = 1
        elif p.returncode:
            print("   ", l)
print("\n".join(why))
