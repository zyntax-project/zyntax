from dataclasses import dataclass, field
@dataclass
class T:
    items: list[int] = field(default_factory=list)
    names: dict[str, int] = field(default_factory=dict)
t = T()
t.items.append("x"); t.items.append(1)
t.names["a"] = "b"; t.names[2] = 3
print(t)
def f(xs: list[int]) -> list[int]:
    xs.append(None)
    return xs
ys: list[int] = [1, 2]
zs = f(ys)
zs.append("z")
print(ys, zs is ys)
counts = {}
for w in "a b a".split():
    counts[w] = counts.get(w, 0) + 1
counts["total"] = sum(counts.values()) / 2
print(counts)
stack = [1]
while stack:
    top = stack.pop()
    if top == 1: stack.extend(["two", None])
    print(top)
memo = {0: 0}
def fib(n):
    if n not in memo: memo[n] = fib(n - 1) + fib(n - 2) if n > 1 else 1.5
    return memo[n]
print(fib(10), memo[0], memo[1])
m = [[0.0] * 2 for _ in range(2)]
m[0][0] = 1
m[1][1] += 1
print(m)
t2 = [0.5] * 3
t2[0], t2[1] = 1, 2
print(t2, sum(t2), max(t2), sorted(t2), t2.index(2), 1 in t2)
