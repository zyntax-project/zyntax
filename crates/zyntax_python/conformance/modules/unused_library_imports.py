# Libraries imported and never read, beside one that is read only inside a
# function and one bound under another name.
import re
import decimal
import collections as unused_collections
from itertools import chain, groupby
import collections as counted


def count(words):
    return counted.Counter(words).most_common(2)


def nothing():
    import re as never_read
    return 1


print(count(["a", "b", "a", "c", "a", "b"]), nothing())
