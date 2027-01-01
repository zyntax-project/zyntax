class dict_keys:
    def __init__(self, mapping: Any) -> None:
        self.mapping: Any = mapping
    def __iter__(self):
        return list(self.mapping)
    def __len__(self) -> int:
        return len(self.mapping)
    def __contains__(self, x: Any) -> bool:
        return x in self.mapping
    def __repr__(self) -> str:
        return "dict_keys(" + repr(list(self.mapping)) + ")"
    def __eq__(self, other: Any) -> bool:
        return __view_is_set(other) and set(self) == set(other)
    def __le__(self, other: Any) -> bool:
        return set(self) <= set(other)
    def __lt__(self, other: Any) -> bool:
        return set(self) < set(other)
    def __ge__(self, other: Any) -> bool:
        return set(self) >= set(other)
    def __gt__(self, other: Any) -> bool:
        return set(self) > set(other)
    def __and__(self, other: Any) -> Any:
        return set(self) & set(other)
    def __or__(self, other: Any) -> Any:
        return set(self) | set(other)
    def __sub__(self, other: Any) -> Any:
        return set(self) - set(other)
    def __xor__(self, other: Any) -> Any:
        return set(self) ^ set(other)
    def __rand__(self, other: Any) -> Any:
        return set(other) & set(self)
    def __ror__(self, other: Any) -> Any:
        return set(other) | set(self)
    def __rsub__(self, other: Any) -> Any:
        return set(other) - set(self)
    def __rxor__(self, other: Any) -> Any:
        return set(other) ^ set(self)
    def isdisjoint(self, other: Any) -> bool:
        return set(self).isdisjoint(set(other))
class dict_items:
    def __init__(self, mapping: Any) -> None:
        self.mapping: Any = mapping
    def __iter__(self):
        return list(self.mapping.items())
    def __len__(self) -> int:
        return len(self.mapping)
    def __contains__(self, x: Any) -> bool:
        return isinstance(x, tuple) and len(x) == 2 and x[0] in self.mapping and self.mapping[x[0]] == x[1]
    def __repr__(self) -> str:
        return "dict_items(" + repr(list(self.mapping.items())) + ")"
    def __eq__(self, other: Any) -> bool:
        return __view_is_set(other) and set(self) == set(other)
    def __le__(self, other: Any) -> bool:
        return set(self) <= set(other)
    def __lt__(self, other: Any) -> bool:
        return set(self) < set(other)
    def __ge__(self, other: Any) -> bool:
        return set(self) >= set(other)
    def __gt__(self, other: Any) -> bool:
        return set(self) > set(other)
    def __and__(self, other: Any) -> Any:
        return set(self) & set(other)
    def __or__(self, other: Any) -> Any:
        return set(self) | set(other)
    def __sub__(self, other: Any) -> Any:
        return set(self) - set(other)
    def __xor__(self, other: Any) -> Any:
        return set(self) ^ set(other)
    def __rand__(self, other: Any) -> Any:
        return set(other) & set(self)
    def __ror__(self, other: Any) -> Any:
        return set(other) | set(self)
    def __rsub__(self, other: Any) -> Any:
        return set(other) - set(self)
    def __rxor__(self, other: Any) -> Any:
        return set(other) ^ set(self)
    def isdisjoint(self, other: Any) -> bool:
        return set(self).isdisjoint(set(other))
class dict_values:
    def __init__(self, mapping: Any) -> None:
        self.mapping: Any = mapping
    def __iter__(self):
        return list(self.mapping.values())
    def __len__(self) -> int:
        return len(self.mapping)
    def __repr__(self) -> str:
        return "dict_values(" + repr(list(self.mapping.values())) + ")"
def __view_is_set(x: Any) -> bool:
    return isinstance(x, set) or isinstance(x, frozenset) or isinstance(x, dict_keys) or isinstance(x, dict_items)
def __view_keys(x: Any) -> Any:
    if isinstance(x, dict):
        return dict_keys(x)
    return x.keys()
def __view_items(x: Any) -> Any:
    if isinstance(x, dict):
        return dict_items(x)
    return x.items()
def __view_values(x: Any) -> Any:
    if isinstance(x, dict):
        return dict_values(x)
    return x.values()
