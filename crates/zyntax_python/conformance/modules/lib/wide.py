# Ints past 64 bits in a module. The program that imports it asks for them.
LIMIT = 2**80


def over(n):
    return n * 2**62 > LIMIT
