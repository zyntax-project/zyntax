# A loop that pops tuples from the list it grows; the pop's failure path
# has no tuple to hand on.
def walk(limit):
    seen = set()
    stack = [(0, 0)]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        for dx, dy in ((0, 1), (1, 0)):
            q = (p[0] + dx, p[1] + dy)
            if q[0] < limit and q[1] < limit:
                stack.append(q)
    return len(seen)


stack = [(0, 0)]
count = 0
while stack:
    p = stack.pop()
    count += 1
    if p[0] < 3:
        stack.append((p[0] + 1, p[1]))
print(count, walk(3))
