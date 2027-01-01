local M = {total = 0}
function M.kind(t) if t == nil then return "nil" end if not t then return "no" end return type(t) end
function M.add(n) M.total = M.total + n return M.total end
local C = {}
C.__index = C
function C.new(x) return setmetatable({x = x, n = 0}, C) end
function C:inc(k) self.n = self.n + (k or 1) return self.n end
M.Counter = C
return M
