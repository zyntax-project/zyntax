class Account:
    def __init__(self, owner):
        self.owner = owner
        self.cents = 0
    def deposit(self, n):
        self.cents += n
    def withdraw(self, n):
        if n <= self.cents:
            self.cents -= n
            return True
        return False
a = Account('ada')
for i in range(1000):
    a.deposit(i * 7)
    if i % 3 == 0:
        a.withdraw(i * 5)
print(a.cents)
