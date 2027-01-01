import itertools
from itertools import *
def loud(n):
    for i in range(n):
        print("<", i, ">", end=" ")
        yield i
def nat():
    n = 0
    while True:
        yield n
        n += 1
for x in islice(loud(9), 2): print(x)
print(list(islice(nat(), 2, 10, 3)), list(islice([1, 2, 3], None)), list(islice("abcdef", 1, None, 2)))
c = count(5, 5)
print(next(c), next(c), [x for _, x in zip(range(3), count(1))])
print(list(islice(cycle("ab"), 5)), list(repeat(7, 3)), list(islice(repeat("z"), 2)))
for x in chain([1], "ab", loud(2)): print(x)
print(list(chain.from_iterable([[1, 2], (3,), {4}])), list(itertools.chain()))
print(list(islice(accumulate(nat()), 5)), list(accumulate([3, 1, 2], max)), list(accumulate([1, 2], initial=10)), list(accumulate([1, 2, 3], lambda a, b: a * b)))
print(list(takewhile(lambda v: v < 4, nat())), list(dropwhile(lambda v: v < 2, [1, 2, 1])))
print(list(filterfalse(None, [0, 1, ""])), list(filterfalse(lambda v: v % 2, range(5))))
print(list(compress("abcd", [1, 0, 1])), list(starmap(pow, [(2, 3), (3, 2)])))
print(list(zip_longest([1, 2, 3], "a", fillvalue="-")), list(zip_longest("ab", [1])), list(zip_longest()))
print(list(pairwise([1, 2, 3])), list(batched("abcde", 2)), list(pairwise([1])))
print(list(product([1, 2], "ab")), list(product([0, 1], repeat=2)), list(product()), list(product([], [1])))
print(list(permutations([1, 2, 3], 2)), len(list(permutations(range(4)))), list(permutations([], 0)), list(permutations([1], 2)))
print(list(combinations("abcd", 2)), list(combinations([1, 2], 3)), list(combinations_with_replacement("ab", 2)), list(combinations([1], 0)))
for k, g in groupby("aabccc"): print(k, list(g))
for k, g in groupby(sorted(["bb", "a", "cc"], key=len), key=len): print(k, next(g))
a, b = tee(loud(3))
print(next(a), next(a), next(b), list(a), list(b))
for p in product(range(3), repeat=3):
    if sum(p) == 4:
        print(p); break
try: islice([1], -1)
except ValueError as e: print(e)
try: next(islice([], 2))
except StopIteration: print("stop")
it = iter([1, 2, 3, 4, 5])
print(list(islice(it, 2)), list(it))
def gen(x, n): return islice(x, n)
print(sum(gen(count(), 4)), max(accumulate([1, 2])), sorted(chain([3], [1])), dict(zip("ab", count())))
