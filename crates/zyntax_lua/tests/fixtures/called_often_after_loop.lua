-- One long call, then many short ones: the body is compiled once the
-- calls make it hot. The function recurses, which keeps its callers
-- from inlining it.
local function work(n)
  if n < 0 then return work(-n) end
  local a = 0
  for i = 1, n do a = a + i % 7 end
  return a
end
local x = work(30000000)
local y = 0
for _ = 1, 200000 do y = y + work(500) end
print(x + y)
