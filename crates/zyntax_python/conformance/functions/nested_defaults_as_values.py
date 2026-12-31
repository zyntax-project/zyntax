# A nested function with defaults, returned and called through a value,
# gives what it returns whatever its type.
class C:
    def __init__(self, k): self.k = k
    def m(self): return self.k
def outer(k):
    def acc(step=2):
        return [k, step]
    return acc
def made(k):
    def acc(step=2):
        if step == 0: return None
        return C(k + step)
    return acc
def typed(k):
    def acc(step=2) -> int:
        return k * step
    return acc
print(outer(5)(3), outer(5)())
print(made(5)(3).m(), made(5)().m(), made(5)(0))
print(typed(5)(3), typed(5)())
