def show(pairs):
    for left, right in pairs:
        print(left + right)
pairs = [(1.0, 2.0)]
show(pairs)
another = [(1.0, 2.0)]
same = another
same[0] = (3, 4)
show(another)
def mutate(pairs):
    pairs[0] = (1, 2)
third = [(1.0, 2.0)]
mutate(third)
show(third)
pairs[0] = (1, 2)
show(pairs)
alias = pairs
alias[0] = (3.0, 4.0)
show(pairs)
