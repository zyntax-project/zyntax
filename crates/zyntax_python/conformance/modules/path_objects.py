from pathlib import Path
import pathlib, os, tempfile
p = Path("/tmp") / "a.txt"; print(p, p.name, p.suffix, p.exists())
q = Path("src", "pkg//mod.tar.gz")
print(q, repr(q), q.name, q.stem, q.suffix, q.suffixes, q.parent, q.parent.parent, q.parts, str(q), list(q.parents)[0])
print(q.with_suffix(".py"), q.with_name("z"), q.with_stem("s"), q.is_absolute(), p.is_absolute(), "x" / Path("y"), Path("a/b") == Path("a") / "b", Path("."), Path())
print(Path("/a/b/c").relative_to("/a"), Path("/a/b").is_relative_to("/a"), Path("a/b.py").match("*.py"), sorted([Path("b"), Path("a")]), Path("x").joinpath("y", "z"))
base = Path(tempfile.gettempdir()) / f"zypy_pl_{os.getpid()}"
base.mkdir(); (base / "sub" / "deep").mkdir(parents=True, exist_ok=True)
f = base / "one.txt"
print(f.write_text("line1\nline2\n"), f.read_text().splitlines(), f.is_file(), base.is_dir())
with f.open() as h: print(h.readline().strip())
with open(f) as h: print(len(h.read()))
(base / "sub" / "two.txt").write_text("x"); (base / "sub" / "t.py").touch()
print(sorted(x.name for x in base.iterdir()), [x.name for x in base.glob("*.txt")], sorted(x.name for x in base.rglob("*.txt")))
try: (base / "none").read_text()
except FileNotFoundError as e: print("FNF")
for x in [f, base / "sub" / "two.txt", base / "sub" / "t.py"]: x.unlink()
f.unlink(missing_ok=True)
for x in [base / "sub" / "deep", base / "sub", base]: x.rmdir()
print(base.exists(), isinstance(p, pathlib.Path), {Path("a"): 1}[Path("a")], Path.cwd() == Path(os.getcwd()))
