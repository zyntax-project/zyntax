table = []
for i in range(256):
    c = i
    for _ in range(8):
        c = (c >> 1) ^ 0xEDB88320 if c & 1 else c >> 1
    table.append(c)
def crc(data):
    r = 0xFFFFFFFF
    for b in data:
        r = table[(r ^ b) & 255] ^ (r >> 8)
    return r ^ 0xFFFFFFFF
print(crc(b'hello world'))
