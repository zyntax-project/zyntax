def digit_sum(n):
    s = 0
    while n > 0:
        s += n % 10
        n //= 10
    return s
def power(b, e):
    if e == 0:
        return 1
    half = power(b, e // 2)
    if e % 2:
        return half * half * b
    return half * half
print(digit_sum(power(3, 100)))
