import string
from string import ascii_uppercase as up
print(string.ascii_lowercase, string.digits, string.punctuation)
print(up, string.ascii_letters, string.hexdigits, string.octdigits)
print(repr(string.whitespace), len(string.printable), "q" in string.printable)
print(string.capwords("hello big  world"), string.capwords("a-b", "-"))
print("".join(c for c in "Hi, you!" if c not in string.punctuation))
print({c: string.ascii_lowercase.index(c) for c in "abc"})
