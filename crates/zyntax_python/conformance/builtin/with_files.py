# `with` closes a file however its block ends, and one name may hold
# files of either mode
import os
import tempfile

path = os.path.join(tempfile.gettempdir(), "zypy_with_files_%d.txt" % os.getpid())

def write(text):
    with open(path, "w") as f:
        f.write(text)
        return len(text)

def read():
    with open(path) as f:
        return f.read()

print(write("one\ntwo\n"), repr(read()))
try:
    with open(path, "w") as f:
        f.write("partial")
        raise ValueError("x")
except ValueError as e:
    print(e, f.closed)
print(read())
with open(path, "a") as f:
    print("five", file=f)
with open(path, "rb") as f:
    print(f.read(4), len(f.read()))
with open(path) as f:
    for i, line in enumerate(f, 1):
        print(i, repr(line))
for source in [open(path), ["x"]]:
    print([line for line in source])
os.remove(path)
try:
    with open(path) as f:
        print("no")
except OSError as e:
    print(type(e).__name__)
