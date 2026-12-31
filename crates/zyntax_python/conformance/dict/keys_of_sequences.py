# A key built from a sequence outlives the call that stored it.
def reshape(given):
    out = {}
    for key in given:
        out[key] = given[key]
    return out


def store(letters, player):
    key = tuple(letters)
    seen = {}
    seen[(key, player)] = 1
    print(seen, (key, player) in seen)
    for held, owner in seen:
        print(held, owner)
    return seen


memo = {}


def visit(letters, player):
    key = (tuple(letters), player)
    if key in memo:
        return 1
    memo[key] = [player]
    return 0


kept = store(list("ab"), "X")
print(kept)
print(reshape({"a": 1}), reshape([1, 0]))
hits = 0
for turn in range(3):
    for i in range(200):
        hits += visit(list(str(i)), "X")
print(hits, len(memo))
try:
    print(memo[(tuple(["no", "way"]), "O")])
except KeyError as e:
    print(e.args)
