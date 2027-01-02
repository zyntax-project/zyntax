digits = [1]
for k in range(2, 101):
    carry = 0
    for i in range(len(digits)):
        v = digits[i] * k + carry
        digits[i] = v % 10
        carry = v // 10
    while carry:
        digits.append(carry % 10)
        carry //= 10
print(sum(digits))
