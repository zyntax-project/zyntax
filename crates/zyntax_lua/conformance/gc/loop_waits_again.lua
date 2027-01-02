-- A loop that waits for a finalizer and keeps nothing it makes ends
-- each time its function runs, compiled or not.
local function wait()
  local u
  local b
  local finish = false
  u = setmetatable({}, {__gc = function() finish = true end})
  b = {34}
  repeat u = {} until finish
  assert(b[1] == 34)
  finish = false
  u = setmetatable({}, {__gc = function() finish = true end})
  repeat u = {x = 1}; u.x = u.x + 1 until finish
  return b[1]
end
local sum = 0
for _ = 1, 20 do sum = sum + wait() end
print(sum)
