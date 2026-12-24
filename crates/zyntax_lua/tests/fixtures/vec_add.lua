-- A loop adding overloaded vectors runs long enough to leave the
-- interpreter, and short enough runs follow it.
local Vec3 = {}
Vec3.__index = Vec3
Vec3.__add = function (a, b)
  return setmetatable({x = a.x + b.x, y = a.y + b.y, z = a.z + b.z}, Vec3)
end

local function new(x, y, z)
  return setmetatable({x = x, y = y, z = z}, Vec3)
end

local function total(n)
  local a = new(1.0, 2.0, 3.0)
  local b = new(4.0, 5.0, 6.0)
  local acc = new(0.0, 0.0, 0.0)
  for _ = 1, n do
    acc = acc + a
    acc = acc + b
  end
  return math.floor(acc.x + acc.y + acc.z)
end

print(total(2000000))
print(total(3))
print(total(0))
print(total(1500001))
