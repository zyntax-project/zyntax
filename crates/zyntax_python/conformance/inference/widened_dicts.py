CACHE = {}
def get(k):
    if k not in CACHE: CACHE[k] = k * 2
    return CACHE[k]
print(get(4), get("s"), CACHE)
class LL:
    def __iter__(self):
        yield "a"
        yield "b"
print("".join(LL()), "-".join(c for c in LL()))
def put(d, k, v): d[k] = v
d = {"a": 1}
put(d, 3, "x")
print(d)
e = {1: 2}
put(e, 5, 6)
print(e)
