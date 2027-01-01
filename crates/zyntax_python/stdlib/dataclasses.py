# The functions of the standard `dataclasses` module. What they know of a
# class is in the methods the decorator gives it: `__astuple__`, the names
# of its fields with what they hold, `__replace__`, and `__fields__`,
# which an instance has as `__own_fields__`.

import copy


class Field:
    def __init__(self, name: str, init: bool, repr: bool, compare: bool):
        self.name = name
        self.init = init
        self.repr = repr
        self.compare = compare


def is_dataclass(obj: Any) -> bool:
    return hasattr(obj, "__astuple__")


def _values(obj: Any, called: str) -> list:
    if not hasattr(obj, "__astuple__"):
        raise TypeError(f"{called}() should be called on dataclass instances")
    return obj.__astuple__()


def _as_dict(obj: Any, make: Any) -> Any:
    if hasattr(obj, "__astuple__"):
        pairs: list = []
        for name, value in obj.__astuple__():
            pairs.append((name, _as_dict(value, make)))
        if make is not None:
            return make(pairs)
        named: dict = {}
        for name, value in pairs:
            named[name] = value
        return named
    if isinstance(obj, list):
        items: list = []
        for v in obj:
            items.append(_as_dict(v, make))
        return items
    if isinstance(obj, tuple):
        parts: list = []
        for v in obj:
            parts.append(_as_dict(v, make))
        return tuple(parts)
    if isinstance(obj, dict):
        table: dict = {}
        for k in obj:
            table[_as_dict(k, make)] = _as_dict(obj[k], make)
        return table
    return copy.deepcopy(obj)


def _as_tuple(obj: Any, make: Any) -> Any:
    if hasattr(obj, "__astuple__"):
        values: list = []
        for name, value in obj.__astuple__():
            values.append(_as_tuple(value, make))
        if make is not None:
            return make(values)
        return tuple(values)
    if isinstance(obj, list):
        items: list = []
        for v in obj:
            items.append(_as_tuple(v, make))
        return items
    if isinstance(obj, tuple):
        parts: list = []
        for v in obj:
            parts.append(_as_tuple(v, make))
        return tuple(parts)
    if isinstance(obj, dict):
        table: dict = {}
        for k in obj:
            table[_as_tuple(k, make)] = _as_tuple(obj[k], make)
        return table
    return copy.deepcopy(obj)


def asdict(obj: Any, *, dict_factory: Any = None) -> Any:
    _values(obj, "asdict")
    return _as_dict(obj, dict_factory)


def astuple(obj: Any, *, tuple_factory: Any = None) -> Any:
    _values(obj, "astuple")
    return _as_tuple(obj, tuple_factory)


def replace(obj: Any, /, **changes) -> Any:
    _values(obj, "replace")
    return obj.__replace__(changes)
