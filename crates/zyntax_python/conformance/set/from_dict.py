d = {"b": 1, "a": 2}
print(sorted(set(d)), sorted(frozenset(d)), sorted(set(d.keys())), len(set({(1, 2): 3})))
print(set({1: 2}), sorted(set({1.5: 2, 2.5: 1})), {1} | set({2: 0}))


def kinds(x):
    return len(set(x))


print(kinds(d), kinds([1, 1]), kinds("aab"), kinds({3}))
