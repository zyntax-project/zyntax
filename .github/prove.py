"""Build programs, run them where nothing else is, compare with `run`.

prove.py same <lang> <binary> <jobs> <program>...
prove.py time <lang> <binary> <rounds> <program>...
"""
import concurrent.futures as cf, os, re, shutil, statistics, subprocess, sys, tempfile, time

MODE, LANG, BINARY, N = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3]), int(sys.argv[4])
PROGRAMS = [os.path.abspath(p) for p in sys.argv[5:]]
WORK = tempfile.mkdtemp(prefix="prove-")
QUIET = {"RUST_LOG": "off"}
RUN_ENV = {k: v for k, v in os.environ.items() if not k.startswith(("ZYNTAX_", "ZYLUA_", "ZYPY_"))} | QUIET
BARE_ENV = {"PATH": "/nonexistent", "HOME": "/nonexistent", "TMPDIR": WORK} | QUIET

def go(cmd, cwd, env, limit=180):
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=limit)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return "timeout", b"", b""

def build(program, k):
    src, name = os.path.dirname(program), os.path.basename(program)
    empty = os.path.join(WORK, f"empty{k}")
    os.makedirs(empty)
    exe = os.path.join(WORK, f"prog{k}")
    b = go([BINARY, "build", name, "-o", exe], src, RUN_ENV)
    return src, name, empty, exe, b

def same(item):
    k, program = item
    src, name, empty, exe, b = build(program, k)
    ran = go([BINARY, "run", name], src, RUN_ENV)
    short = "/".join(program.split("/")[-2:])
    if b[0] != 0 or not os.path.exists(exe):
        # A program that does not compile is refused by both.
        cause = lambda e: e.split(b"Caused by:")[-1]
        kind = "refused-by-both" if ran[0] in (1, 3) and not ran[1] and cause(ran[2]) == cause(b[2]) else "BUILD-FAILED"
        return kind, short, b[2][-400:].decode(errors="replace"), ran[0]
    here = os.path.join(empty, "program")
    shutil.move(exe, here)
    # A warning about the source is given when it is compiled.
    def judge(got):
        if got[:2] == ran[:2] and ran[2] in (got[2], b[2] + got[2]):
            return "same"
        times = lambda x: re.sub(rb"\d+\.\d+", b"T", x)
        if got[0] == ran[0] and got[2] == ran[2] and times(got[1]) == times(ran[1]):
            return "same-but-times"
    got = go([here], empty, BARE_ENV)
    verdict = judge(got)
    if not verdict and judge(go([here], src, RUN_ENV)):
        verdict = "same-beside-its-files"
    left = sorted(set(os.listdir(empty)) - {"program"})
    os.remove(here)
    if verdict:
        return verdict, short, "", ran[0]
    again = go([BINARY, "run", name], src, RUN_ENV)
    if again[:2] != ran[:2]:
        return "varies-by-run", short, "", ran[0]
    what = [w for w, a, b in zip(("status", "stdout", "stderr"), got, ran) if a != b]
    def tail(x):
        return x if isinstance(x, (int, str)) else x[-300:].decode(errors="replace")
    i = {"status": 0, "stdout": 1, "stderr": 2}[what[0]]
    if what[0] == "stdout":
        g, r = got[1].splitlines(), ran[1].splitlines()
        at = next((n for n in range(min(len(g), len(r))) if g[n] != r[n]), min(len(g), len(r)))
        detail = f"line {at+1}: built {g[at:at+2]} run {r[at:at+2]} | built stderr {tail(got[2])!r}"
    else:
        detail = f"built {got[0]} {tail(got[2])!r} run {ran[0]} {tail(ran[2])!r}"
    return "DIFFERS " + "+".join(what), short, detail + (f" left {left}" if left else ""), ran[0]

def wall(cmd, cwd, env):
    t = time.perf_counter()
    subprocess.run(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return (time.perf_counter() - t) * 1e3

if MODE == "same":
    counts = {}
    with cf.ThreadPoolExecutor(N) as pool:
        for kind, short, detail, status in pool.map(same, enumerate(PROGRAMS)):
            counts[kind] = counts.get(kind, 0) + 1
            if kind not in ("same", "same-but-times"):
                print(f"{kind}: {short} (run status {status}) {detail}", flush=True)
    print("PROVE", LANG, sys.platform, counts, flush=True)
    sys.exit(any(k.startswith(("DIFFERS", "BUILD")) for k in counts))

print(f"{LANG} runtime {os.path.getsize(BINARY)/1e6:.1f} MB")
print(f"{'program':28} {'size MB':>8} {'added KB':>9} {'true ms':>8} {'run ms':>8} {'built ms':>9} {'built/run':>9}")
for k, program in enumerate(PROGRAMS):
    src, name, empty, exe, b = build(program, k)
    if b[0] != 0:
        print(f"{name:28} build failed: {b[2][-300:]!r}")
        continue
    size = os.path.getsize(exe)
    rows = {"true": ["/usr/bin/true"], "run": [BINARY, "run", program], "built": [exe]}
    times = {r: [] for r in rows}
    for i in range(N + 2):
        for r, cmd in rows.items():
            t = wall(cmd, src if r == "run" else empty, RUN_ENV if r == "run" else BARE_ENV)
            if i >= 2:
                times[r].append(t)
    m = {r: statistics.median(t) for r, t in times.items()}
    print(f"{name:28} {size/1e6:8.1f} {(size-os.path.getsize(BINARY))/1e3:9.0f} {m['true']:8.2f} {m['run']:8.2f} {m['built']:9.2f} {m['built']/m['run']:9.2f}", flush=True)
shutil.rmtree(WORK, ignore_errors=True)
