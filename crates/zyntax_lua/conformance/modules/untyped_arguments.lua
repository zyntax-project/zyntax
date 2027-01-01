-- What a file passes to another's functions, and stores in its tables,
-- is of any type.
local M = require "lib.counter"
print(M.kind(1), M.kind(nil), M.kind({}), M.kind(false))
local c = M.Counter.new("q")
print(c.x, c:inc(), c:inc(2.5), c.n)
c.n = "5"
print(c:inc())
c.x = nil
print(c.x)
M.total = "7"
print(M.add(1), M.add(0.5), M.total)
M.Counter.inc = function(self, k) return "new" end
print(c:inc())
