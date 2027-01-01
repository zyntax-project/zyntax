# Slices of lists made from sets and dicts of tuples hold live tuples.
words = 'the cat the dog a cat the'.split()
pairs = {}
for a, b in zip(words, words[1:]): pairs[(a, b)] = pairs.get((a, b), 0) + 1
print(sorted(pairs)[:2])
s = {('a', i) for i in range(5)}
print(sorted(s)[:2])
d = {('a', i): i for i in range(5)}
print(list(d)[-2:])
print(pairs)
x = list(d)
y = x[1:3]
x = None
print(y, d)
