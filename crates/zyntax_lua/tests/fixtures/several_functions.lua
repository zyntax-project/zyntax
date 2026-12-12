-- A chunk that calls several functions the program defines, so the first
-- round of bodies built on demand holds more than one.
local Counter = {}
Counter.__index = Counter

function Counter.new(step)
  return setmetatable({ n = 0, step = step }, Counter)
end

function Counter:bump()
  self.n = self.n + self.step
  return self
end

function Counter:get()
  return self.n
end

local function twice(c)
  c:bump()
  c:bump()
  return c:get()
end

local function total(limit)
  local c = Counter.new(3)
  local sum = 0
  for i = 1, limit do
    sum = sum + twice(c)
  end
  return sum
end

print(total(1000))
