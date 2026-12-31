import sys

print("whole", flush=True)
print("partial", end="", flush=True)
sys.stdout.flush()
print(" last", end="")
sys.exit(3)
