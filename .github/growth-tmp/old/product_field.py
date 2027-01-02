class A:
    def __init__(self):
        self.p = 1
    def mul(self, x):
        self.p *= x
a = A()
for i in range(1, 31):
    a.mul(i)
print(a.p)
