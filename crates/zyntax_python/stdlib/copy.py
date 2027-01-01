# The standard `copy` module. A container's copy holds what the container
# does; an instance's is made by `__clone__`, which gives a new instance with
# the same fields, and `__deepen__`, which copies what those fields hold.


class Error(Exception):
    pass


error = Error


def _kept(x: Any) -> bool:
    return (
        x is None
        or isinstance(x, (int, float, str, bool, bytes, frozenset, tuple))
    )


def _cloned(x: Any) -> Any:
    made: Any = __clone__(x)
    if __absent__(made):
        if callable(x):
            return x
        raise TypeError(f"cannot pickle '{type(x).__name__}' object")
    return made


def copy(x: Any) -> Any:
    if hasattr(x, "__copy__"):
        return x.__copy__()
    if isinstance(x, list):
        return x[:]
    if isinstance(x, (dict, set)):
        return x.copy()
    if _kept(x):
        return x
    return _cloned(x)


def deepcopy(x: Any, memo: Any = None) -> Any:
    if memo is None:
        made: dict = {}
        return _deep(x, made)
    return _deep(x, memo)


def _deep(x: Any, memo: Any) -> Any:
    if x is None or isinstance(x, (int, float, str, bool, bytes)):
        return x
    place = id(x)
    if place in memo:
        return memo[place]
    if hasattr(x, "__deepcopy__"):
        own: Any = x.__deepcopy__(memo)
        memo[place] = own
        return own
    if isinstance(x, list):
        items: Any = x[:]
        memo[place] = items
        for i in range(len(items)):
            items[i] = _deep(items[i], memo)
        return items
    if isinstance(x, tuple):
        parts: list = []
        same = True
        for v in x:
            part: Any = _deep(v, memo)
            if not isinstance(v, (int, float, str)) and part is not v:
                same = False
            parts.append(part)
        # A copy of what holds the tuple may have made this one.
        if place in memo:
            return memo[place]
        if same:
            return x
        whole: Any = tuple(parts)
        memo[place] = whole
        return whole
    if isinstance(x, dict):
        table: Any = x.copy()
        memo[place] = table
        table.clear()
        for k in x:
            table[_deep(k, memo)] = _deep(x[k], memo)
        return table
    if isinstance(x, set):
        members: Any = x.copy()
        memo[place] = members
        members.clear()
        for v in x:
            members.add(_deep(v, memo))
        return members
    if isinstance(x, frozenset):
        return frozenset([_deep(v, memo) for v in x])
    instance: Any = _cloned(x)
    if instance is x:
        return x
    memo[place] = instance
    __deepen__(instance, memo)
    return instance
