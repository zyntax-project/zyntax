# A variable may be named like a class; its methods are still the value's
def last(L):
    return L[-1]

def at(L, i):
    return L[i]

def sizes(Xs, D, S, T):
    Xs.append(4)
    return len(Xs), len(D), D.get("a"), S.upper(), S[-1], T[-1], Xs.index(4)

def grid(M):
    Total = 0
    for Row in M:
        Row[-1] += 1
        for j in range(len(Row)):
            Total += Row[-j]
    return Total, M[-1][-1]

print(last([2, 1]), at([5, 6, 7], -3))
print(sizes([1, 2], {"a": 3}, "word", (1, 2.5)))
print(grid([[1, 2], [3, 4]]))
L = [1, 2, 3]
print(L[-2], L.count(2))
L.reverse()
print(L, L.pop())
