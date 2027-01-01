# Ints past 64 bits in a module that a program of narrow ints imports.
LIMIT = 2**80


def over(n):
    return n * 2**62 > LIMIT
