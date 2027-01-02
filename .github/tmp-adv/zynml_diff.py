"""Run every ZynML program of the repository on the old and new builds."""
import glob, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
bins = os.path.abspath(sys.argv[1])
def run(b, f, prof):
    try:
        p = subprocess.run([f"{bins}/zynml-{b}", "run", "--profile", prof, f], capture_output=True,
                           text=True, errors="replace", timeout=40, env=dict(os.environ, NO_COLOR="1"))
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return "timeout", "", ""
def one(job):
    f, prof = job
    old, new = run("M", f, prof), run("H", f, prof)
    if old[:2] != new[:2]:            # a program that varies by itself is not a difference
        old2 = run("M", f, prof)
        return f, prof, old, new, old2[:2] != old[:2]
    return f, prof, old, new, None
files = sorted(glob.glob("crates/zynml/**/*.zynml", recursive=True)) + sorted(glob.glob("/tmp/zy/*.zynml"))
ok = bad = 0
with ThreadPoolExecutor(3) as ex:
    for f, prof, old, new, varies in ex.map(one, [(f, p) for f in files for p in ("classic", "tiered-dev", "tiered-prod")]):
        if varies is None: ok += 1; print("same", old[0], prof, f); continue
        bad += not varies
        print("VARIES" if varies else "DIFF", prof, f, "\n  old", old[0], old[1][-300:], old[2][-300:], "\n  new", new[0], new[1][-300:], new[2][-500:])
print("same", ok, "different", bad)
