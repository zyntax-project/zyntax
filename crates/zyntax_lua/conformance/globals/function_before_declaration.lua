-- A global function is nil until its declaration runs.
local function call_later() return later(1) end
print(pcall(call_later))
print(type(later), later == nil)
print(pcall(function() return later((print("argument"))) end))
function later(x) return x + 1 end
print(call_later(), type(later))

do
  goto past
end
function skipped() return "never" end
::past::
print(skipped, pcall(function() return skipped() end))

local seen = setmetatable({}, {__mode = "k"})
function keyed() end
seen[keyed] = "kept"
collectgarbage()
print(seen[keyed], next(seen) == keyed)
