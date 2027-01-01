local M = require "lib.util_makes"
local t, get = M.make()
t.v = "main"; t[1] = false
print(get(t))
print(t.f(1.5), pcall(t.f, "x"))
