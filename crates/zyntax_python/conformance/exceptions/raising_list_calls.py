# A call that would hand back a list raises instead: there is no list to
# release.


def parse(s, sep):
    try:
        a, b, c = s.partition(sep)
        return len(a)
    except ValueError:
        return -1


def split_count(s, sep):
    try:
        parts = s.split(sep)
        return len(parts)
    except ValueError:
        return -1


def run():
    total = 0
    for i in range(20000):
        total += parse("a-b", "-" if i % 2 else "")
    print(total)


run()
total = 0
for i in range(20000):
    total += split_count("a,b", "," if i % 3 else "")
print(total)
