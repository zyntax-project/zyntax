# The words of array('q') are plain ints, whatever they look like.
from array import array

low = -(2**63)
a = array("q", [low, low + 5, low + 2**31, low + 2**32 - 1, low + 2**32, -1, 2**63 - 1])
print(a.tolist(), a[1], a[1] - low, max(a), min(a))
for i in range(len(a)):
    print(a[i], a[i] + 1 if a[i] < 2**63 - 1 else "most", a[i] // 3, a[i] % 1000, a[i] == low + i)
xs = [v for v in a]
xs.sort()
print(xs, sum([v // 8 for v in a]), {v: 1 for v in a}[low + 5])
