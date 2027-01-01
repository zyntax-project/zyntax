-- Tail calls made from deep in a recursion that is not one, and a
-- recursion that is none at all.
local function count(n, acc) if n == 0 then return acc end return count(n - 1, acc + 1) end
local function nest(n)
  if n == 0 then return count(100000, 0) end
  return 1 + nest(n - 1)
end
print(nest(30000))
local function sum(n) if n == 0 then return 0 end return n + sum(n - 1) end
print(sum(100000))
local function forever(n) return 1 + forever(n + 1) end
print(pcall(forever, 1) == false)
-- A variable to close, or a loop over an iterator, keeps the frame.
local closed = 0
local function keep(n)
  local _ <close> = setmetatable({}, {__close = function() closed = closed + 1 end})
  if n == 0 then return closed end
  return keep(n - 1)
end
print(keep(1000), closed)
