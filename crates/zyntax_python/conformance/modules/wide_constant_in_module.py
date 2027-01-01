# zypy: bigint
import lib.wide
from lib.wide import LIMIT, over


def product(xs):
    r = 1
    for x in xs:
        r *= x
    return r


print(LIMIT, lib.wide.LIMIT + 1, over(5), over(10**6))
print(product([2**40, 2**40]), product([2**40, 2**40]) == LIMIT)
