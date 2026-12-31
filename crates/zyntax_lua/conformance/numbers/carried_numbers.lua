-- Two numbers that may be integers or floats, carried round a loop and
-- handed on to one another, keep their own values.

local function gcd(a, b)
  while b ~= 0 do a, b = b, a % b end
  return a
end
print(gcd(48, 18), gcd(48.0, 18), gcd(48, 18.0))

local function fib(n, a, b)
  for _ = 1, n do a, b = b, a + b end
  return a, b
end
print(fib(10, 0, 1))
print(fib(10, 0.5, 1))

local function swap(n, a, b, c)
  for _ = 1, n do
    local kept = a
    a, b = b % 7, c - 0.5
    c = kept
  end
  return a, b, c
end
print(swap(1, 1, 2, 3))
print(swap(5, 1, 20, 3))
print(swap(5, 1.5, 20, 3))

local function last_two(n, a, b)
  local before
  for i = 1, n do
    before = a
    if i % 2 == 0 then a = b else a = a + 1 end
    b = before
  end
  return before, a, b
end
print(last_two(7, 1, 10))
print(last_two(7, 1.25, 10))
