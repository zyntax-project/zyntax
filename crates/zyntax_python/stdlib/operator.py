# The functions of the standard `operator` module that make functions.


def itemgetter(*items):
    first: Any = items[0]

    def one(obj):
        return obj[first]

    def several(obj):
        return tuple([obj[item] for item in items])

    if len(items) == 1:
        return one
    return several


def _follow(obj, path):
    value: Any = obj
    for name in path:
        value = getattr(value, name)
    return value


def attrgetter(*attrs):
    paths = [str(attr).split(".") for attr in attrs]

    def one(obj):
        return _follow(obj, paths[0])

    def several(obj):
        return tuple([_follow(obj, path) for path in paths])

    if len(attrs) == 1:
        return one
    return several
