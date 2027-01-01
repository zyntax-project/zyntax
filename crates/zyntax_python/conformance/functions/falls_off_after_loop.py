# A function that falls off its end after a loop returns None.
def find(rows, k):
    for name, v in rows:
        if name == k: return name, v
rows = [('a', 1), ('b', 2)]
miss = hit = 0
for i in range(20000):
    if find(rows, 'abz'[i % 3]) is None: miss += 1
    else: hit += 1
print(miss, hit)
def f2(rows, k):
    i = 0
    while i < len(rows):
        if rows[i][0] == k: return rows[i][1]
        i += 1
n = 0
for i in range(20000):
    if f2(rows, 'abz'[i % 3]) is None: n += 1
print(n)
def f3(xs, k):
    for x in xs:
        if x > k: return [x, k]
n = 0
for i in range(20000):
    if f3([1,2,3], i % 5) is None: n += 1
print(n)
def f4(xs, k):
    for x in xs:
        if x > k: return 'yes'
n = 0
for i in range(20000):
    if f4([1,2,3], i % 5) is None: n += 1
print(n)
