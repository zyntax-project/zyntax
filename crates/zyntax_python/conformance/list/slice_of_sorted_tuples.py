# A slice of a list made from a set or dict holds what the list does.
def show(s, d):
    print(sorted(s)[:2], sorted(s)[0], sorted(s)[::-2])
    print(list(d)[1:3], list(d)[1:2] + sorted(s)[:1])
    for a, b in sorted(s)[:2]:
        print(a, b)
    print([b for a, b in list(d)[3:]], len(sorted(s)[:2]))
    xs = sorted(s)[:3]
    xs.append(("z", 9))
    xs[0] = ("y", 8)
    print(xs, max(xs), ("z", 9) in xs)
    print(sorted(d.keys())[:2], sorted(d.items())[:2])


s = {("abc", i) for i in range(5)}
d = {("k" * 3, i): [i] for i in range(5)}
show(s, d)
print(sorted(s)[:2], sorted(s, key=lambda t: -t[1])[:2])
print(sorted({(1, 2.5): "x"})[:1], sorted({1.5, 2.5})[:1], sorted({"b", "a"})[:1])
words = "the cat the dog a cat the".split()
pairs = {}
for a, b in zip(words, words[1:]):
    pairs[(a, b)] = pairs.get((a, b), 0) + 1
print(sorted(pairs)[:2], sorted(pairs))
