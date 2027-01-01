-- A metamethod stores into the table it is called with, which keeps its
-- values wherever it is read afterwards.
local function str(t) t.n = "s" end
do local t = setmetatable({n = 1}, {__newindex = str}) t.zz = 1 print(t.n .. "") end
do local t = setmetatable({n = 1}, {__newindex = str}) local k = "zz" t[k] = 1 print(t.n .. "") end
do local t = setmetatable({n = 1}, {__call = str}) t() print(t.n .. "") end
do local t = setmetatable({n = 1}, {__close = str}) do local c <close> = t end print(t.n .. "") end
do local t = setmetatable({n = 1}, {__gc = function(o) o.n = "s" print(o.n .. "") end}) end
collectgarbage() collectgarbage()
do
  local C = {}
  C.__index = C
  function C.__newindex(t, k, v) rawset(t, k, {v}) end
  function C.new() return setmetatable({n = 1}, C) end
  local a, b = C.new(), C.new()
  a.q = 2
  a.q = 3
  b.q = 4
  a.n = a.n + 1.5
  print(type(a.q), b.q[1], a.n, b.n)
end
