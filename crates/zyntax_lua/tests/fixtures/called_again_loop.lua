-- A long loop in a function called twice: the second call starts in
-- code that has no optimised body to enter.
local function work()
  local a = 0
  for i = 1, 100000000 do a = a + i % 7 end
  return a
end
local x = work()
local y = work()
print(x + y)
