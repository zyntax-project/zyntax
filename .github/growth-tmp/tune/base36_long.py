def decode(s):
    v = 0
    for c in s:
        d = ord(c) - 48 if c <= '9' else ord(c) - 87
        v = v * 36 + d
    return v
print(decode('thequickbrownfoxjumps'))
