# operator.itemgetter and attrgetter, and its functions as values.
import operator
from operator import attrgetter, itemgetter

rows = [("b", 2), ("a", 3), ("c", 1)]
print(sorted(rows, key=itemgetter(1)), sorted(rows, key=operator.itemgetter(0)))
print(itemgetter(1, 0)(rows[0]), max(rows, key=itemgetter(1)))


class Person:
    def __init__(self, name, age):
        self.name = name
        self.age = age


people = [Person("bo", 30), Person("al", 25)]
print([p.name for p in sorted(people, key=attrgetter("age"))])
print(attrgetter("name", "age")(people[0]))
print(operator.add(1, 2), operator.mul(3, 4))
