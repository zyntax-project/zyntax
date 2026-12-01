-- One long call, then many short ones: the body is compiled once the
-- calls make it hot. The function recurses, which keeps its callers
-- from inlining it.
local function work(n)
  if n < 0 then return work(-n) end
  local a = 0
  for i = 1, n do a = a + i % 7 end
  return a
end
-- Lets the compiles under way finish: the trace has to show what was
-- decided before the program calls again or exits.
local function settle()
  local start = os.time()
  while os.time() - start < 2 do end
end
local x = work(30000000)
settle()
local y = 0
for _ = 1, 200000 do y = y + work(500) end
settle()
print(x + y)
