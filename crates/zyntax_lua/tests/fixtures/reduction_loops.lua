-- Loops that add vectors build them inside the function and run a
-- constant count, so the loop holds the components in scalars. Whether the sums are exact integers
-- decides whether the loop can be replaced by its closed form, and the
-- output is the same either way.
local Vec3 = {}
Vec3.__index = Vec3
Vec3.__add = function (a, b)
  return setmetatable({x = a.x + b.x, y = a.y + b.y, z = a.z + b.z}, Vec3)
end

local function new(x, y, z)
  return setmetatable({x = x, y = y, z = z}, Vec3)
end

local function whole()
  local a = new(1.0, 2.0, 3.0)
  local b = new(4.0, 5.0, 6.0)
  local acc = new(0.0, 0.0, 0.0)
  for _ = 1, 3000000 do
    acc = acc + a
    acc = acc + b
  end
  return acc.x, acc.y, acc.z
end

local function fractional()
  local a = new(0.1, 0.2, 0.3)
  local b = new(0.25, 0.5, 0.75)
  local acc = new(0.0, 0.0, 0.0)
  for _ = 1, 3000000 do
    acc = acc + a
    acc = acc + b
  end
  return acc.x, acc.y, acc.z
end

local function beyond()
  local a = new(1099511627776.0, 3.0, 5.0)
  local b = new(1099511627777.0, 4.0, 6.0)
  local acc = new(0.0, 0.0, 0.0)
  for _ = 1, 3000000 do
    acc = acc + a
    acc = acc + b
  end
  return acc.x, acc.y, acc.z
end

local function mixed()
  local a = new(1.0, 0.5, -3.0)
  local b = new(2.0, 0.25, -4.0)
  local acc = new(7.0, 0.0, 9.0)
  for _ = 1, 3000000 do
    acc = acc + a
    acc = acc + b
  end
  return acc.x, acc.y, acc.z
end

local function negative_zero()
  local a = new(-0.0, 0.0, -0.0)
  local b = new(-0.0, -0.0, 0.0)
  local acc = new(-0.0, -0.0, 0.0)
  for _ = 1, 3000000 do
    acc = acc + a
    acc = acc + b
  end
  return acc.x, acc.y, acc.z
end

-- The sign of a zero is read through a division.
local function text(x)
  if x == 0 then
    return 1 / x < 0 and "-0" or "0"
  end
  return string.format("%.17g", x)
end

local function show(x, y, z)
  print(text(x) .. " " .. text(y) .. " " .. text(z))
end

show(whole())
show(fractional())
show(beyond())
show(mixed())
show(negative_zero())
