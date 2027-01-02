delay = 1
waits = []
for attempt in range(100):
    waits.append(delay)
    delay = min(delay * 2, 60)
print(sum(waits))
