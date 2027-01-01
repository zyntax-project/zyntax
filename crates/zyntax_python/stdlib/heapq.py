# The heap functions of the standard `heapq` module. A heap is a list, and
# these leave it in the order the standard module's own functions do.


def _siftdown(heap, startpos, pos):
    newitem = heap[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        parent = heap[parentpos]
        if newitem < parent:
            heap[pos] = parent
            pos = parentpos
            continue
        break
    heap[pos] = newitem


def _siftup(heap, pos):
    endpos = len(heap)
    startpos = pos
    newitem = heap[pos]
    childpos = 2 * pos + 1
    while childpos < endpos:
        rightpos = childpos + 1
        if rightpos < endpos and not heap[childpos] < heap[rightpos]:
            childpos = rightpos
        heap[pos] = heap[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    heap[pos] = newitem
    _siftdown(heap, startpos, pos)


def heappush(heap, item):
    heap.append(item)
    _siftdown(heap, 0, len(heap) - 1)


def heappop(heap):
    if len(heap) == 0:
        raise IndexError("index out of range")
    lastelt = heap.pop()
    if len(heap) > 0:
        returnitem = heap[0]
        heap[0] = lastelt
        _siftup(heap, 0)
        return returnitem
    return lastelt


def heapreplace(heap, item):
    if len(heap) == 0:
        raise IndexError("index out of range")
    returnitem = heap[0]
    heap[0] = item
    _siftup(heap, 0)
    return returnitem


def heappushpop(heap, item):
    if len(heap) > 0 and heap[0] < item:
        returnitem = heap[0]
        heap[0] = item
        _siftup(heap, 0)
        return returnitem
    return item


def heapify(x):
    for i in reversed(range(len(x) // 2)):
        _siftup(x, i)


def nlargest(n, iterable, key=None):
    if n <= 0:
        return []
    if key is None:
        return sorted(iterable, reverse=True)[:n]
    return sorted(iterable, key=key, reverse=True)[:n]


def nsmallest(n, iterable, key=None):
    if n <= 0:
        return []
    if key is None:
        return sorted(iterable)[:n]
    return sorted(iterable, key=key)[:n]


# The sources are read one item at a time; of equal items the one of the
# earlier source comes first.
def merge(*iterables, key=None, reverse=False):
    sources: list[Any] = []
    heads: list[Any] = []
    keys: list[Any] = []
    for iterable in iterables:
        source: Any = iter(iterable)
        for first in source:
            sources.append(source)
            heads.append(first)
            keys.append(first if key is None else key(first))
            break
    while len(sources) > 0:
        best = 0
        for i in range(1, len(sources)):
            if reverse:
                if keys[best] < keys[i]:
                    best = i
            elif keys[i] < keys[best]:
                best = i
        yield heads[best]
        more = False
        for item in sources[best]:
            heads[best] = item
            keys[best] = item if key is None else key(item)
            more = True
            break
        if not more:
            del sources[best]
            del heads[best]
            del keys[best]
