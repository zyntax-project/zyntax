import random

r = random.Random(42)
print(r.random(), r.randint(1, 100), r.choice("abcdef"), r.uniform(1, 2), r.getrandbits(40), r.randrange(0, 50, 5))
xs = list(range(10))
r.shuffle(xs)
print(xs, r.sample(range(100), 5), r.choices([1, 2, 3], k=4), r.gauss(0, 1), r.gauss(0, 1))
a = random.Random(2**40 + 7)
b = random.Random(-3)
random.seed(5)
print(a.random(), b.random(), random.random())
a.seed(1)
print([a.randrange(10) for _ in range(5)], max(a.random() for _ in range(2000)))
try:
    r.randint(5, 1)
except ValueError as e:
    print(e)
