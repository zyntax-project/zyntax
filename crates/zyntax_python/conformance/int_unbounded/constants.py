# Int literals and constant expressions past 64 bits.
print(2**100, -2**100, 10**30, 123456789012345678901234567890)
print(0xffffffffffffffff, 0xffffffffffffffffffffffff, 0o7777777777777777777777777)
print(0b11111111111111111111111111111111111111111111111111111111111111111111, 1_000_000_000_000_000_000_000)
print(0xfffffffffffffffffffffffffffffffffffffffffffffffffffffff)
print(-9223372036854775808, 9223372036854775807, -9223372036854775809, 9223372036854775808)
print(2**64 - 1, 2**64 // 3, 2**64 % 1000, 1 << 70, (1 << 70) >> 68, ~(2**70), 10**400 // 10**398)
print(type(2**100), type(2**100) is int, isinstance(2**100, int), isinstance(2**100, float))
x = 2**100
y = -x
print(x, y, x + y, type(x + y), x if x else 0, not x, bool(x))
BIG: int = 5
print(BIG + 2**70)
