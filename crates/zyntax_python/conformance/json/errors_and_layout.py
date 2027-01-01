import json
print(json.dumps({"b": 1, "a": [1, {"z": None}]}, indent=2, sort_keys=True))
try: json.loads("{bad")
except json.JSONDecodeError as e: print("JE", e, e.pos, e.lineno)
for bad in ('', '[1,\n 2', '"abc', '{"a" 1}', '[1] x', 'nul'):
    try: json.loads(bad)
    except ValueError as e: print(type(e).__name__, e)
d = {"s": "é\n\"q\"", "f": 1.5, "t": True, "n": None, "l": [], "d": {}, 3: (1, 2)}
print(json.dumps(d), json.dumps(d, ensure_ascii=False)); print(json.dumps(d, indent="\t")); print(json.dumps(d, separators=(",", ":")))
class P:
    def __init__(self): self.x = 1
print(json.dumps([P()], default=lambda o: {"x": o.x}))
try: json.dumps({"p": P()}, indent=1)
except TypeError as e: print(e)
import io
f = io.StringIO(); json.dump([1, 2], f); print(f.getvalue()); json.dump({"a": 1}, f, indent=1); print(f.getvalue())
print(json.load(io.StringIO('{"k": [1, 2.5, "x"]}')))
