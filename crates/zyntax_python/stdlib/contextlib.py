# The context managers of the standard `contextlib` module.


class _GeneratorContextManager:
    def __init__(self, gen):
        self.gen: Any = gen

    def __enter__(self) -> Any:
        try:
            return next(self.gen)
        except StopIteration:
            raise RuntimeError("generator didn't yield")

    def __exit__(self, kind: Any, error: Any, trace: Any) -> bool:
        if error is None:
            try:
                next(self.gen)
            except StopIteration:
                return False
            raise RuntimeError("generator didn't stop")
        try:
            self.gen.throw(error)
        except StopIteration as stopped:
            return stopped is not error
        except BaseException as raised:
            if raised is error:
                return False
            raise
        raise RuntimeError("generator didn't stop after throw()")


def contextmanager(func):
    def helper(*args, **kwds):
        return _GeneratorContextManager(func(*args, **kwds))

    return helper


class suppress:
    def __init__(self, *exceptions: Any):
        self.exceptions: Any = exceptions

    def __enter__(self) -> None:
        pass

    def __exit__(self, kind: Any, error: Any, trace: Any) -> bool:
        if error is None:
            return False
        return isinstance(error, self.exceptions)


class nullcontext:
    def __init__(self, enter_result: Any = None):
        self.enter_result: Any = enter_result

    def __enter__(self) -> Any:
        return self.enter_result

    def __exit__(self, kind: Any, error: Any, trace: Any) -> bool:
        return False


class closing:
    def __init__(self, thing: Any):
        self.thing: Any = thing

    def __enter__(self) -> Any:
        return self.thing

    def __exit__(self, kind: Any, error: Any, trace: Any) -> bool:
        self.thing.close()
        return False
