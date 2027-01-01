import heapq
from heapq import heappush, heappop
h = []
for p, t in [(3, "c"), (1, "a"), (2, "b"), (1, "A")]: heapq.heappush(h, (p, t))
print(h)
while h: print(heapq.heappop(h), end=" ")
print()
xs = [5, 3, 8, 1, 9, 2, 7]
heapq.heapify(xs); print(xs, xs[0])
print(heapq.heappushpop(xs, 4), heapq.heapreplace(xs, 0), xs)
print(heapq.nlargest(3, [5, 1, 9, 7]), heapq.nsmallest(2, ["b", "a", "c"]))
print(heapq.nlargest(2, [{"v": 1}, {"v": 5}, {"v": 3}], key=lambda d: d["v"]))
print(heapq.nsmallest(2, ["ccc", "a", "bb"], key=len))
print(list(heapq.merge([1, 4, 7], [2, 5], (0, 9))), list(heapq.merge([3, 1], [2], reverse=True)))
try: heappop([])
except IndexError as e: print(e)
def dijkstra(graph, start):
    dist = {start: 0}
    queue = [(0, start)]
    while queue:
        d, node = heappop(queue)
        if d > dist.get(node, float("inf")): continue
        for other, w in graph[node].items():
            nd = d + w
            if nd < dist.get(other, float("inf")):
                dist[other] = nd
                heappush(queue, (nd, other))
    return dist
print(dijkstra({"a": {"b": 7, "c": 3}, "b": {"d": 2}, "c": {"b": 1, "d": 8}, "d": {}}, "a"))
class Task:
    def __init__(self, pri, name): self.pri = pri; self.name = name
    def __lt__(self, other): return self.pri < other.pri
q = []
for t in [Task(3, "x"), Task(1, "y"), Task(2, "z")]: heappush(q, t)
print([heappop(q).name for _ in range(3)])
hf = [2.5, 1.5]; heapq.heapify(hf); heappush(hf, 0.5); print(hf)
