function g() end
print(g == g)
local a, b = g, g
print(a == b, rawequal(a, g))
local t = {}; t[g] = 1; print(t[g])
print(pcall(function() return h end))
print(pcall(function() return h() end))
function h() return "h" end
print(type(h), h())
local function use(f) return f end
print(use(g) == g, use(h) == h, h == g)
local old = h
function k() return 1 end
local k1 = k
k = function() return 2 end
print(k1 == k, k1(), k())
print(_G.g == g)
local function rec(n) if n == 0 then return g end return rec(n - 1) end
print(rec(3) == g)
print(tostring(g) == tostring(g))
if m == nil then print("no m yet") end
function m() end
print(m ~= nil)
