-- Leading zeros go between a number's sign or base and its digits; `inf` is
-- padded with spaces, and a precision drops them from an integer.
local inf = 1 / 0
print(string.format("[%05.1f] [%05.1f] [%+08g] [%010e] [%-7G]", inf, -inf, inf, -inf, inf))
print(string.format("[%05x] [%05X] [%06d] [%08.2f] [%+08g] [%3x]", 0xab, 0xcd, -42, -1.5, 2.5, 0xffff))
print((string.format("%08f", inf - inf):gsub("-", " ")))
print(string.format("[%012a] [%-12a] [%012a] [%+012.1A]", 1.0, 1.0, -0.5, 1.5))
print(string.format("[%#08x] [%#08X] [%#08o] [%#8x] [%#x]", 0xab, 0xcd, 8, 0xab, 0))
print(string.format("[%05.3d] [%05.3x] [%08.5d] [%05.0d]", 7, 10, -7, 1))
print(string.format("[%E] [%8G] [%08E]", inf, -inf, inf))
