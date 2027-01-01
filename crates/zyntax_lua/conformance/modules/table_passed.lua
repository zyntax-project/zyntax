local M = require "lib.stores"
local t = {5, v = 1}
M.f(t)
print(t.v, t[1])
