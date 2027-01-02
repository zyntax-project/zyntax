#!/usr/bin/env python3
"""The bodies of some speed-suite programs as every tier runs them, with
exits and without, under out/<program>/<exits|none>."""
import importlib.util
import os
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("speed_run", "crates/zyntax_python/benchmarks/speed/run.py")
speed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(speed)
zypy, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
for name in sys.argv[3:]:
    kernel, extra, _, files = speed.SUITE[name]
    for kind, more in (("exits", {}), ("none", {"ZYNTAX_DISABLE_INT_EXIT": "1"})):
        d = speed.stage(kernel, files, True)
        to = os.path.join(out, name, kind)
        os.makedirs(to)
        env = dict(os.environ, ZYPY_LLVM="1", ZYNTAX_DUMP_HIR_DIR=to, ZYNTAX_TRACE_OPT_PHASES="1", ZYNTAX_OSR_TRACE="1", **more)
        p = subprocess.run([zypy, "run", os.path.join(d, kernel), "-n", "1"] + extra, cwd=d, env=env, capture_output=True, text=True)
        open(os.path.join(out, name, kind + ".log"), "w").write(p.stderr)
        shutil.rmtree(d, ignore_errors=True)
        # The same without the dumps: what the optimizing tier spends, and
        # each iteration's time once it is in.
        d = speed.stage(kernel, files, True)
        for trace in ({}, {"ZYNTAX_OSR_TRACE": "1"}):
            p = subprocess.run([zypy, "run", os.path.join(d, kernel), "-n", "8"] + extra, cwd=d,
                               env=dict(os.environ, ZYPY_LLVM="1", **trace, **more), capture_output=True, text=True)
            if trace:
                ms = [float(x) for x in re.findall(r"llvm install ([0-9.]+) ms", p.stderr)]
                print(f"{name:20}{kind:6} installs {len(ms):3} {sum(ms):7.1f} ms")
            else:
                print(f"{name:20}{kind:6}", *(f"{float(x) * 1e3:7.1f}" for x in p.stdout.split() if x[0].isdigit()))
        shutil.rmtree(d, ignore_errors=True)
