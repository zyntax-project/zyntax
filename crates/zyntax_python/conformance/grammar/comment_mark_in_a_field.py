# A `#` in the string of a replacement field starts no comment.
d = {"#": 1}
x = f"{d["#"]}"; y = (z := 4)
print(x, y, z, f"{255:#x}")


def missing():
    name = f"{d["#"]}"; raise FileNotFoundError(name)


try:
    missing()
except OSError as e:
    print("caught", e)
