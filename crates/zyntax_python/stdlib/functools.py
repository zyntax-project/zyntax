# The functions of the standard `functools` module that make functions.


def update_wrapper(wrapper, wrapped):
    wrapper.__name__ = getattr(wrapped, "__name__", "function")
    wrapper.__qualname__ = getattr(wrapped, "__qualname__", "function")
    wrapper.__doc__ = getattr(wrapped, "__doc__", None)
    wrapper.__wrapped__ = wrapped
    return wrapper


def wraps(wrapped):
    def named(wrapper):
        return update_wrapper(wrapper, wrapped)

    return named


def partial(func, /, *args, **keywords):
    def partial(*more, **named):
        merged: dict = {}
        for key in keywords:
            merged[key] = keywords[key]
        for key in named:
            merged[key] = named[key]
        return func(*args, *more, **merged)

    partial.func = func
    partial.args = args
    partial.keywords = keywords
    return partial


class _CmpKey:
    def __init__(self, obj, cmp):
        self.obj: Any = obj
        self.cmp: Any = cmp

    def __lt__(self, other):
        return self.cmp(self.obj, other.obj) < 0

    def __gt__(self, other):
        return self.cmp(self.obj, other.obj) > 0

    def __le__(self, other):
        return self.cmp(self.obj, other.obj) <= 0

    def __ge__(self, other):
        return self.cmp(self.obj, other.obj) >= 0

    def __eq__(self, other):
        return self.cmp(self.obj, other.obj) == 0


def cmp_to_key(mycmp):
    def key(obj):
        return _CmpKey(obj, mycmp)

    return key


class CacheInfo:
    def __init__(self, hits, misses, maxsize, currsize):
        self.hits = hits
        self.misses = misses
        self.maxsize: Any = maxsize
        self.currsize = currsize

    def __repr__(self):
        return f"CacheInfo(hits={self.hits}, misses={self.misses}, maxsize={self.maxsize}, currsize={self.currsize})"


def _cached(func, maxsize):
    store: dict = {}
    hits = 0
    misses = 0

    def cached(*args, **kwargs):
        nonlocal hits, misses
        key: Any = args
        if len(kwargs) > 0:
            key = (args, tuple([(k, kwargs[k]) for k in kwargs]))
        if key in store:
            hits += 1
            found: Any = store[key]
            if maxsize is not None:
                del store[key]
                store[key] = found
            return found
        misses += 1
        result: Any = func(*args, **kwargs)
        if maxsize is None:
            store[key] = result
        elif maxsize > 0:
            if key not in store and len(store) >= maxsize:
                for oldest in store:
                    break
                del store[oldest]
            store[key] = result
        return result

    def cache_info():
        return CacheInfo(hits, misses, maxsize, len(store))

    def cache_clear():
        nonlocal hits, misses
        store.clear()
        hits = 0
        misses = 0

    cached.cache_info = cache_info
    cached.cache_clear = cache_clear
    return update_wrapper(cached, func)


def cache(user_function):
    return _cached(user_function, None)


def lru_cache(maxsize=128, typed=False):
    if callable(maxsize):
        return _cached(maxsize, 128)

    def cached_with(user_function):
        return _cached(user_function, maxsize)

    return cached_with
