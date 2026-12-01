-- A long loop in a function called twice: the second call starts in
-- code that has no optimised body to enter.
local function work()
  local a = 0
  for i = 1, 100000000 do a = a + i % 7 end
  return a
end
-- Lets the compiles under way finish: the trace has to show what was
-- decided before the program calls again or exits.
local function settle()
  local start = os.time()
  while os.time() - start < 2 do end
end
local x = work()
settle()
local y = work()
settle()
print(x + y)
