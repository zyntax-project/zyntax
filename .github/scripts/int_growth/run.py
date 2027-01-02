#!/usr/bin/env python3
"""What the growth analysis picks for each everyday program, beside what the
program needs: whether it raises with machine ints, and whether exact ints
give what CPython prints."""
import glob
import os
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import growth

zypy = os.path.abspath(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
run = lambda argv, **env: subprocess.run(argv, capture_output=True, text=True, env=dict(os.environ, ZYPY_LLVM="1", **env))
print(f"{'program':24}{'picks':>7}{'nested':>8}{'words':>12}{'exact':>8}  verdict")
for p in sorted(glob.glob(os.path.join(here, "programs", "*.py"))):
    want = run([sys.executable, p]).stdout
    picks = []
    for flat in (False, True):
        growth.FLAT = flat
        picks.append(bool(growth.decide(p)[0]))
    w, x = run([zypy, "run", p]), run([zypy, "run", p], ZYPY_BIGINT="1")
    words = "right" if w.stdout == want else "raises" if "OverflowError" in w.stderr else "WRONG"
    exact = "right" if x.stdout == want else "WRONG"
    needs = words != "right"
    verdict = ["ok", "needless"][picks[1]] if not needs else ["MISSED", "ok"][picks[1]]
    print(f"{os.path.basename(p)[:-3]:24}{picks[0]!s:>7}{picks[1]!s:>8}{words:>12}{exact:>8}  {verdict}")
    for r, s in ((w, words), (x, exact)):
        if s == "WRONG":
            print("    ", r.stdout[-200:], r.stderr[-300:])
