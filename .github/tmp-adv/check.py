"""Run each probe on the old and new binaries, in both modes, free and on
one CPU, and compare with the old binary, the reference and itself."""
import os, subprocess, sys, shutil
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__))
bins = os.path.abspath(sys.argv[1])
bad = 0
def run(argv, **env):
    p = subprocess.run(argv, capture_output=True, text=True, errors="replace", cwd=here,
                       env=dict(os.environ, NO_COLOR="1", **env), timeout=120)
    return p.returncode, p.stdout, p.stderr
def one(name):
    lua = name.endswith(".lua")
    lang = "zylua" if lua else "zypy"
    flag = "ZYLUA_LLVM" if lua else "ZYPY_LLVM"
    ref = shutil.which("lua5.4") if lua else sys.executable
    want = run([ref, name]) if ref else None
    lines = []
    for env in ({}, {flag: "1"}):
        old = run([f"{bins}/{lang}-M", "run", name], **env)
        seen = {}
        for pin in ([], ["taskset", "-c", "0"]) if shutil.which("taskset") else ([],):
            for _ in range(8):
                got = run(pin + [f"{bins}/{lang}-H", "run", name], **env)
                seen[got] = seen.get(got, 0) + 1
        for got, n in seen.items():
            if got[:2] != old[:2] or len(seen) > 1:
                lines.append(f"DIFF-OLD {name} {env} x{n}: {got}\n   old {old}")
            if want and (got[1] != want[1] or (got[0] == 0) != (want[0] == 0)):
                lines.append(f"DIFF-REF {name} {env} x{n}: {got}\n   ref {want}")
    return name, lines
with ThreadPoolExecutor(3) as ex:
    for name, lines in ex.map(one, sorted(f for f in os.listdir(here) if f.endswith((".lua", ".py")) and f != "check.py")):
        print("ok  " if not lines else "BAD ", name)
        for l in lines: print("  ", l[:1500])
        bad += bool(lines)
print("bad", bad)
