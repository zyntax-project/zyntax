# print to a file, to a standard stream, to None and to an object
import io
import sys

def out(where):
    print("hi", 3, file=where)

s = io.StringIO()
out(s)
out(None)
out(sys.stdout)
print(repr(s.getvalue()))

class Tee:
    def __init__(self):
        self.parts = []
    def write(self, text):
        self.parts.append(text)
    def flush(self):
        pass

t = Tee()
print("a", "b", sep="-", file=t, flush=True)
print(t.parts)
print("lost", file=sys.stderr)
print("shown", flush=True)
sys.stderr.write("lost\n")
sys.stderr.flush()
old = sys.stdout
sys.stdout = s
print("into the buffer")
sys.stdout = old
print(repr(s.getvalue()))
errors = sys.stderr
sys.stderr = io.StringIO()
print("caught", file=sys.stderr)
print(repr(sys.stderr.getvalue()))
sys.stderr = errors
old.write("direct\n")
