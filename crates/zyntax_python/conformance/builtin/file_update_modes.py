# `r+` writes over what the file holds, `w+` starts empty, and `a+`
# writes at the end wherever it was read.
import os
import tempfile

p = os.path.join(tempfile.gettempdir(), "zypy_update_modes_%d.txt" % os.getpid())


def show():
    with open(p) as f:
        print(repr(f.read()))


with open(p, "w") as f:
    f.write("hello world\n")
with open(p, "r+") as f:
    f.write("J")
show()
with open(p, "r+") as f:
    text = f.read()
    f.write("more")
print(repr(text))
show()
with open(p, "rb+") as f:
    f.write(b"AB")
show()
with open(p, "r+") as f:
    pass
show()
with open(p, "a+") as f:
    f.write("two\n")
    f.seek(0)
    print(repr(f.read()))
    f.seek(0)
    f.write("three\n")
show()
with open(p, "w+") as f:
    print(repr(f.read()))
    f.write("x\ny\n")
    f.seek(0)
    print(f.readlines())
show()
os.remove(p)
try:
    open(p, "r+")
except FileNotFoundError:
    print("missing", os.path.exists(p))
with open(p, "a+") as f:
    f.write("fresh")
show()
os.remove(p)
