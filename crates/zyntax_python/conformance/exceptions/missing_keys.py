# a KeyError the library raises carries the key itself
table = {"a": 1, (1, 2): 3}
for key in ["zz", (3, 4), 7, 2.5, None, True]:
    try:
        table[key]
    except KeyError as e:
        print(e, e.args, type(e.args[0]).__name__, repr(e))
try:
    {1: 2}[5]
except KeyError as e:
    print(e.args[0] + 1)
try:
    {1}.remove(4)
except KeyError as e:
    print(e.args[0] + 1)
try:
    del {"x": 1}["y"]
except KeyError as e:
    print(e.args[0] + "!")
try:
    {}.popitem()
except KeyError as e:
    print(e, repr(e))
kept = []
for word in "one two three".split():
    try:
        {}[word + "?"]
    except KeyError as e:
        kept.append(e)
print([e.args[0] for e in kept])
