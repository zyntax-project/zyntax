import os, sys, tempfile, time
from os import path, getcwd
from os.path import isdir, join
print(os.path.join("a", "b"), os.environ.get("NOPE"), sys.version_info[0], os.sep, os.getenv("NOPE", "d"), "PATH" in os.environ)
base = os.path.join(tempfile.gettempdir(), "zypy_os2_" + str(os.getpid()))
os.mkdir(base); print(isdir(base), os.path.isfile(base), os.listdir(base))
os.makedirs(join(base, "x", "y"), exist_ok=True)
with open(join(base, "x", "f.txt"), "w") as f: f.write("hello")
print(sorted(os.listdir(join(base, "x"))), os.path.getsize(join(base, "x", "f.txt")), os.path.isfile(join(base, "x", "f.txt")))
for d, dirs, files in os.walk(base): print(d[len(base):], dirs, files)
os.rename(join(base, "x", "f.txt"), join(base, "g")); print(path.exists(join(base, "g")))
for f in (lambda: os.mkdir(base), lambda: os.listdir(base + "/none")):
    try: f()
    except OSError as e: print(type(e).__name__, str(e).replace(base, "B"))
os.remove(join(base, "g")); os.rmdir(join(base, "x", "y")); os.rmdir(join(base, "x")); os.rmdir(base); print(os.path.exists(base))
print(getcwd() == os.path.abspath("."), os.path.abspath("/a/../b"), os.path.relpath("/a/b/c", "/a/d"), os.path.expanduser("x"))
t = time.time(); time.sleep(0.01); print(time.time() - t >= 0.01, time.time_ns() > 10**18, time.perf_counter_ns() >= 0, sys.platform in ("linux", "darwin"))
