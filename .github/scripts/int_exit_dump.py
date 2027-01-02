#!/usr/bin/env python3
"""The bodies of some speed-suite programs as every tier runs them, with
exits and without, under out/<program>/<exits|none>."""
import importlib.util
import os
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
        env = dict(os.environ, ZYPY_LLVM="1", ZYNTAX_DUMP_HIR_DIR=to, ZYNTAX_TRACE_OPT_PHASES="1", **more)
        p = subprocess.run([zypy, "run", os.path.join(d, kernel), "-n", "1"] + extra, cwd=d, env=env, capture_output=True, text=True)
        open(os.path.join(out, name, kind + ".log"), "w").write(p.stderr)
        shutil.rmtree(d, ignore_errors=True)
