local meta = {}
local function made(a) return setmetatable({n = a}, meta) end
local function bounded(a) return made(a + 1) end
local function looping(n) if n == 0 then return "end" end return looping(n - 1) end
print(bounded(1).n, looping(3))
