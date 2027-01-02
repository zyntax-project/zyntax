def rev(n):
    r = 0
    while n:
        r = r * 10 + n % 10
        n //= 10
    return r
print(rev(123456))
