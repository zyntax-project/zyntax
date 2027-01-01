-- `math.abs` reads a numeral as a float and keeps an integer one.
print(math.abs("-3"), math.abs("0x10"), math.abs(" -5 "), math.abs("2.5"))
print(math.type(math.abs("-3")), math.type(math.abs(-3)), math.abs(math.mininteger))
