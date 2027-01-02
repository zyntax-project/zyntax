# Text of ints past 64 bits, and ints of text.
values = [2**63, -2**63, 2**64 - 1, 10**19, -10**19, 2**100, 3**200, -(3**200), 10**60 + 7]
for a in values:
    print(str(a), repr(a), f"{a}", "%d" % a, "%s" % a, "%+d" % a, "%x" % a, "%o" % a, "%X" % a)
    print(hex(a), oct(a), bin(a), f"{a:,}", f"{a:_}", f"{a:+}", f"{a:x}", f"{a:#x}", f"{a:b}")
    print(f"{a:>70}|{a:<70}|{a:^70}|{a:*^70}|{a:070d}|{a:=+70}")
    print("{:d} {:>50} {!r}".format(a, a, a), format(a, ",d"), "%40d|%-40d|%040d" % (a, a, a))
    print(f"{a:e} {a:.3f} {a:g} {a / 1}", "%.2f" % a, "%e" % a, b"%d %x" % (a, abs(a)))
    print(round(a, -3), round(a, 2), round(a), round(a, -25))
print(int("123456789012345678901234567890"), int("-123456789012345678901234567890"))
print(int("ff" * 10, 16), int("-" + "9" * 25, 10), int("0x" + "f" * 20, 0), int("z" * 20, 36), int("1_000" * 1 + "0" * 20, 10))
for bad in ["12345678901234567890x", "", "--5", "1__0"]:
    try:
        print(int(bad, 10))
    except ValueError as e:
        print("ValueError", e)
