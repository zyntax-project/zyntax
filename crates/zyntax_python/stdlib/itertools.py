# The functions of the standard `itertools` module that a program reaches
# by name. Each gives an iterator that reads its input an item at a time,
# when its next item is asked for.


class _End:
    pass


_END = _End()


class count:
    def __init__(self, start=0, step=1):
        self.n = start
        self.step = step

    def __next__(self):
        value = self.n
        self.n = self.n + self.step
        return value


def cycle(iterable):
    saved = []
    for item in iterable:
        yield item
        saved.append(item)
    while len(saved) > 0:
        for item in saved:
            yield item


class repeat:
    def __init__(self, obj, times=None):
        self.obj = obj
        self.forever = times is None
        self.left = 0
        if times is not None:
            self.left = times

    def __next__(self):
        if not self.forever:
            if self.left <= 0:
                raise StopIteration
            self.left -= 1
        return self.obj


def chain(*iterables):
    for it in iterables:
        for item in it:
            yield item


def chain_from_iterable(iterables):
    for it in iterables:
        for item in it:
            yield item


def _bound(value, name, least):
    if value is None:
        return
    if not isinstance(value, int) or value < least:
        if name == "Step":
            raise ValueError("Step for islice() must be a positive integer or None.")
        if name == "Stop":
            raise ValueError("Stop argument for islice() must be None or an integer: 0 <= x <= sys.maxsize.")
        raise ValueError("Indices for islice() must be None or an integer: 0 <= x <= sys.maxsize.")


def islice(iterable, *bounds):
    start = None
    step = None
    stop = None
    if len(bounds) == 1:
        stop = bounds[0]
        _bound(stop, "Stop", 0)
    elif len(bounds) == 2 or len(bounds) == 3:
        start = bounds[0]
        stop = bounds[1]
        _bound(start, "Indices", 0)
        _bound(stop, "Indices", 0)
        if len(bounds) == 3:
            step = bounds[2]
            _bound(step, "Step", 1)
    elif len(bounds) == 0:
        raise TypeError("islice expected at least 2 arguments, got 1")
    else:
        raise TypeError("islice expected at most 4 arguments, got " + str(len(bounds) + 1))
    last = -1 if stop is None else int(stop)
    return _islice(iterable, 0 if start is None else int(start), last, 1 if step is None else int(step))


def _islice(iterable, wanted: int, stop: int, step: int):
    if stop == 0:
        return
    index = 0
    for item in iterable:
        if index == wanted:
            yield item
            wanted += step
        index += 1
        if index == stop:
            return


def accumulate(iterable, func=None, *, initial=None):
    total = initial
    first = initial is None
    if initial is not None:
        yield initial
    for item in iterable:
        if first:
            total = item
            first = False
        elif func is None:
            total = total + item
        else:
            total = func(total, item)
        yield total


def takewhile(predicate, iterable):
    for item in iterable:
        if not predicate(item):
            return
        yield item


def dropwhile(predicate, iterable):
    dropping = True
    for item in iterable:
        if dropping and predicate(item):
            continue
        dropping = False
        yield item


def filterfalse(predicate, iterable):
    for item in iterable:
        if predicate is None:
            if not item:
                yield item
        elif not predicate(item):
            yield item


def compress(data, selectors):
    for item, chosen in zip(data, selectors):
        if chosen:
            yield item


def starmap(func, iterable):
    for args in iterable:
        yield func(*args)


def zip_longest(*iterables, fillvalue=None):
    sources: list = [_each(it) for it in iterables]
    open_ = [True] * len(sources)
    left = len(sources)
    while left > 0:
        row: list = []
        for i in range(len(sources)):
            item: Any = _END
            if open_[i]:
                item = next(sources[i], _END)
                if item is _END:
                    open_[i] = False
                    left -= 1
            row.append(fillvalue if item is _END else item)
        if left > 0:
            yield tuple(row)


def _each(iterable):
    for item in iterable:
        yield item


def pairwise(iterable):
    last: Any = _END
    for item in iterable:
        if last is not _END:
            yield (last, item)
        last = item


def batched(iterable, n, *, strict=False):
    if n < 1:
        raise ValueError("n must be at least one")
    return _batched(iterable, n, strict)


def _batched(iterable, n: int, strict):
    batch: list = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield tuple(batch)
            batch = []
    if len(batch) > 0:
        if strict:
            raise ValueError("batched(): incomplete batch")
        yield tuple(batch)


def product(*iterables, repeat=1):
    pools = []
    r = 0
    while r < repeat:
        for it in iterables:
            pools.append(list(it))
        r += 1
    if len(pools) == 0:
        yield ()
        return
    for pool in pools:
        if len(pool) == 0:
            return
    positions = [0] * len(pools)
    while True:
        row = []
        k = 0
        while k < len(pools):
            row.append(pools[k][positions[k]])
            k += 1
        yield tuple(row)
        k = len(pools) - 1
        while k >= 0:
            positions[k] += 1
            if positions[k] < len(pools[k]):
                break
            positions[k] = 0
            k -= 1
        if k < 0:
            return


def permutations(iterable, r=None):
    pool = list(iterable)
    n = len(pool)
    if r is None:
        r = n
    if r > n:
        return
    indices = list(range(n))
    cycles = list(range(n, n - r, -1))
    first = []
    for i in range(r):
        first.append(pool[indices[i]])
    yield tuple(first)
    while n > 0:
        i = r - 1
        found = False
        while i >= 0:
            cycles[i] -= 1
            if cycles[i] == 0:
                moved = indices[i]
                del indices[i]
                indices.append(moved)
                cycles[i] = n - i
            else:
                j = cycles[i]
                indices[i], indices[n - j] = indices[n - j], indices[i]
                row = []
                for k in range(r):
                    row.append(pool[indices[k]])
                yield tuple(row)
                found = True
                break
            i -= 1
        if not found:
            return
    return


def combinations(iterable, r):
    pool = list(iterable)
    n = len(pool)
    if r > n:
        return
    indices = list(range(r))
    first = []
    for i in indices:
        first.append(pool[i])
    yield tuple(first)
    while True:
        i = r - 1
        while i >= 0 and indices[i] == i + n - r:
            i -= 1
        if i < 0:
            return
        indices[i] += 1
        j = i + 1
        while j < r:
            indices[j] = indices[j - 1] + 1
            j += 1
        row = []
        for k in indices:
            row.append(pool[k])
        yield tuple(row)


def combinations_with_replacement(iterable, r):
    pool = list(iterable)
    n = len(pool)
    if n == 0 and r > 0:
        return
    indices = [0] * r
    first = []
    for i in indices:
        first.append(pool[i])
    yield tuple(first)
    while True:
        i = r - 1
        while i >= 0 and indices[i] == n - 1:
            i -= 1
        if i < 0:
            return
        value = indices[i] + 1
        j = i
        while j < r:
            indices[j] = value
            j += 1
        row = []
        for k in indices:
            row.append(pool[k])
        yield tuple(row)


def groupby(iterable, key=None):
    current = None
    group: list = []
    started = False
    for item in iterable:
        k = item
        if key is not None:
            k = key(item)
        if started and k == current:
            group.append(item)
        else:
            if started:
                yield (current, _each(group))
            current = k
            group = [item]
            started = True
    if started:
        yield (current, _each(group))


class _Shared:
    """What the iterators of one `tee` read through."""

    def __init__(self, source):
        self.source = source
        self.items: list = []


def _shared_items(shared):
    at = 0
    while True:
        if at == len(shared.items):
            item: Any = next(shared.source, _END)
            if item is _END:
                return
            shared.items.append(item)
        yield shared.items[at]
        at += 1


def tee(iterable, n=2):
    shared = _Shared(_each(iterable))
    return tuple([_shared_items(shared) for _ in range(n)])
