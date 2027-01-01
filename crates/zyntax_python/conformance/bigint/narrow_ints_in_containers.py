# zypy: bigint
# Small ints out of sets, dicts, ranges and arrays, in a program whose lists
# hold ints of any size.
from array import array

s = {1, 2, 3}
d = {1: 10, 2: 20}
print(list(s), sorted(s, reverse=True), [x + 1 for x in s])
print(list(d), list(d.values()), list(d.items()), sorted(d))
print(set(range(4)), sorted(set([4, 5]) | s), s & {2, 3}, {3, 4} - s)
a = array('q', [1, 2, 3])
a.append(4)
print(a, sum(a), list(a), a[1:3])
b = array('i', range(3))
try:
    b.append(2**40)
except OverflowError as e:
    print(e)
print(b, list(b), array('B', {7}), array('h', (1, 2)))
t = [2**70, 1]
t.extend(s)
t.extend(d.values())
print(t)
