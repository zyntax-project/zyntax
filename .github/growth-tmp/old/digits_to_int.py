def parse(s):
    v = 0
    for c in s:
        v = v * 10 + ord(c) - 48
    return v
print(parse('12345678'))
