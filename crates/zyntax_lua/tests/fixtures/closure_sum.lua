-- A loop that calls a closure capturing a variable. The call is inlined
-- and the captured value read once, leaving a counted sum. The trip
-- counts leave different tails after the vector loop.

local function make_step(k)
  return function (acc, i)
    return acc + (i + k) % 8
  end
end

local function sum_1003()
  local step = make_step(3)
  local total = 0
  for i = 0, 1002 do
    total = step(total, i)
  end
  return total
end

local function sum_100000()
  local step = make_step(5)
  local total = 0
  for i = 0, 99999 do
    total = step(total, i)
  end
  return total
end

local function sum_7()
  local step = make_step(1)
  local total = 0
  for i = 0, 6 do
    total = step(total, i)
  end
  return total
end

print(sum_1003())
print(sum_100000())
print(sum_7())
