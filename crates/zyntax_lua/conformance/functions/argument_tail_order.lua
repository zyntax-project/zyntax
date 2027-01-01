local function p(s, ...) io.write(s, " ") return ... end
local n = 0
local function many(k) if k == 0 then return end if k == 1 then return 1 end return 1, 2 end
local function f(a, b, c) print(a, b, c) end
f(p("a", 1), p("b", many(2)))
f(p("a", 1), p("b", many(0)))
local g = f
if n == 1 then g = print end
g(p("a", 1), p("b", many(2)))
local t = {m = f}
t.m(p("a", 1), p("b", many(2)))
