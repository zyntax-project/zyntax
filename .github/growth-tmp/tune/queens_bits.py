def solve(n):
    full = (1 << n) - 1
    def go(cols, left, right):
        if cols == full:
            return 1
        count = 0
        free = full & ~(cols | left | right)
        while free:
            bit = free & -free
            free ^= bit
            count += go(cols | bit, (left | bit) << 1, (right | bit) >> 1)
        return count
    return go(0, 0, 0)
print(solve(7))
