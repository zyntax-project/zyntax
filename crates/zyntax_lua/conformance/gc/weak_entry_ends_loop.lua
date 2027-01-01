-- Waiting for a weak entry to go, in a loop that only makes short-lived
-- tables.
local w = setmetatable({}, {__mode = "v"})
local function put() w.a = {} end
put()
local n = 0
while w.a do
  local x = {}
  n = n + 1
  if n > 2e7 then break end
end
print(w.a == nil)
