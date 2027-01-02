"""Crash rate of programs that end while the optimising tier works."""
import os, subprocess, sys, collections
from concurrent.futures import ThreadPoolExecutor
bins, n = os.path.abspath(sys.argv[1]), int(sys.argv[2])
here = os.path.dirname(os.path.abspath(__file__))
open("/tmp/late.lua", "w").write("local function h(n) local s=0 for i=1,n do s=(s*7+i)%99991 end return s end\nlocal t=0 for i=1,60 do t=t+h(20000) end\nerror('x'..t)\n")
open("/tmp/late.py", "w").write("def h(n):\n    s = 0\n    for i in range(n):\n        s = (s*7+i) % 99991\n    return s\nt = 0\nfor i in range(60):\n    t += h(20000)\nraise ValueError(t)\n")
open("/tmp/exit.py", "w").write("import sys\ndef h(n):\n    s = 0\n    for i in range(n):\n        s = (s*7+i) % 99991\n    return s\nt = 0\nfor i in range(60):\n    t += h(20000)\nsys.exit(3)\n")
def go(a):
    b, f, env = a
    return subprocess.run([b, "run", f], capture_output=True, env=dict(os.environ, **env)).returncode
for lang, files, env in (("zypy", [here + "/claims.py", "/tmp/late.py", "/tmp/exit.py"], {"ZYPY_LLVM": "1"}), ("zylua", ["/tmp/late.lua"], {"ZYLUA_LLVM": "1"})):
    for f in files:
        for b in sorted(x for x in os.listdir(bins) if x.startswith(lang + "-")):
            with ThreadPoolExecutor(3) as ex:
                c = collections.Counter(ex.map(go, [(f"{bins}/{b}", f, env)] * n))
            print(os.path.basename(f), b, dict(c), flush=True)
