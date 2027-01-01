-- A float loop whose start or limit is not a number runs once: the
-- reference leaves only when the start is past the limit.
local nan = 0/0
local function count(a, b, c)
  local n = 0
  for _ = a, b, c or 1 do n = n + 1 end
  return n
end
local function typed(a, b)
  local first, last = a + 0.0, b + 0.0
  local n = 0
  for x = first, last do n = n + 1 end
  for x = first, last, -1 do n = n + 10 end
  return n
end
for i = nan, 3 do io.write(tostring(i ~= i), " ") end print("start")
for i = 1.0, nan do io.write(tostring(i), " ") end print("limit")
for i = 1.0, nan, -1 do io.write(tostring(i), " ") end print("limit, down")
for i = 1.0, 3, nan do io.write(tostring(i), " ") end print("step")
for i = 3.0, 1, nan do io.write(tostring(i), " ") end print("step, past")
for i = -1, nan do io.write(tostring(i), " ") end print("integer loop")
print(count(nan, 3), count(1.0, nan), count(1, nan), count(1.0, 3, nan), count(3.0, 1, nan))
print(count(1.0, 3), count(3.0, 1), count(3.0, 1, -1), count(1.5, 1.5))
print(typed(nan, 1), typed(1, nan), typed(1, 3), typed(3, 1))
