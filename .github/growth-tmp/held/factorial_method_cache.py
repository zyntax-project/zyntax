class Fact:
    def __init__(self):
        self.seen = {0: 1}
    def of(self, n):
        if n not in self.seen:
            self.seen[n] = n * self.of(n - 1)
        return self.seen[n]
print(Fact().of(25))
