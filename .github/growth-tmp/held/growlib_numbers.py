def factorial(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def triangle(n):
    t = 0
    for i in range(n + 1):
        t += i
    return t


def average(xs):
    return sum(xs) / len(xs)
