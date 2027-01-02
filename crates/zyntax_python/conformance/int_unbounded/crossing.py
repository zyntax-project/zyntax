# A hot counter that passes 64 bits part of the way through.
BIG = 2**70


def crossing(n):
    v = BIG // 2**7 - n // 2
    seen = 0
    for i in range(n):
        v += 1
        if v >= 2**63:
            seen += 1
    return v, seen


print(crossing(50000))
