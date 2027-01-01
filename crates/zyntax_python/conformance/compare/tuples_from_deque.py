# Typed tuples a deque holds compare with others read in the same expression.
from collections import deque
q = deque([((1, 2), 0)])
(r, c), d = q.popleft()
n = (r + 1, c + 1)
print(0 <= n[0] < 3)
def bfs(grid, start, goal):
    q = deque([(start, 0)]); seen = {start}
    while q:
        (r, c), d = q.popleft()
        if (r, c) == goal: return d
        for dr, dc in ((1,0),(0,1),(-1,0),(0,-1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < len(grid) and 0 <= n[1] < len(grid[0]) and grid[n[0]][n[1]] != '#' and n not in seen:
                seen.add(n); q.append((n, d + 1))
print(bfs(['..#.', '....', '.##.'], (0, 0), (2, 3)))
