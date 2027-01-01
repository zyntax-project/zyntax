-- When each operand, argument, key and target is read, against code
-- that assigns it while the expression runs.
local log = {}
local function f(t, v) log[#log+1] = t return v end
local function show(name) print(name, table.concat(log, ",")) log = {} end
local _ = f("a", 1) > f("b", 2) show("gt")
local _ = f("a", 1) >= f("b", 2) show("ge")
local _ = f("a", 1) < f("b", 2) show("lt")
local _ = f("a", "x") .. f("b", "y") show("cat")
local function g(t, v) log[#log+1] = t if v == 99 then return nil end return v end
local d = {g("a", 1), 2}
local _ = (g("a", d[1])) > (g("b", d[2])) show("dyn gt")
local i1 = 1; local t1 = {10, 20}; t1[i1] = (function() i1 = 2; return 5 end)() print("store", t1[1], t1[2])
local t2 = {10}; local u2 = {20}; local o2 = t2; t2[1] = (function() t2 = u2; return 5 end)() print("storeobj", o2[1], u2[1])
local i3 = 1; local t3 = {10, 20}; print("idx", t3[(function() t3 = {7,8}; return 2 end)()])
local fn4 = function(x) return "old" .. x end; print("callee", fn4((function() fn4 = function() return "new" end return 1 end)()))
local o5 = {n="o"} function o5:m(x) return self.n .. x end; print("recv", o5:m((function() o5 = {n="p", m=function() return "bad" end} return 1 end)()))
local x6 = 1; local r6 = -x6 + (function() x6 = 5 return 1 end)() print("neg", r6)
local x7 = 1; local r7 = (x7) + (function() x7 = 5 return 1 end)() print("paren", r7)
local x8 = "p"; local r8 = x8 .. (function() x8 = "q" return "z" end)() print("cat", r8)
local x9 = "p"; local r9 = x9 == (function() x9 = "z" return "z" end)() print("eq", r9)
local x10 = 1 local function up() local function w() x10 = x10 + 10 return 1 end return x10 + w() end print("upv", up(), x10)
gx = 1; do local r = gx + (function() gx = 10 return 1 end)() print("glob", r) end
local x11 = 1; local a11, b11, c11 = x11, (function() x11 = 2 return x11 end)(), x11 print("local", a11, b11, c11)
local x12 = 1; local a12, b12, c12; a12, b12, c12 = x12, (function() x12 = 2 return x12 end)(), x12 print("assign", a12, b12, c12)
local x13 = 1; local t13 = {x13, (function() x13 = 2 return x13 end)(), x13, k = x13, [x13] = x13, z = (function() x13 = 3 return 3 end)(), w = x13} print("ctor", t13[1], t13[2], t13[3], t13.k, t13.z, t13.w)
local x14 = 1; local function v(...) return ... end print("va", v(x14, (function() x14 = 2 return x14 end)(), x14))
local x15 = 1; local function v() return x15, (function() x15 = 2 return x15 end)(), x15 end print("ret", v())
local x16 = 1; print("max", math.max(x16, (function() x16 = 9 return 0 end)()), string.format("%d %d %d", x16, (function() x16 = 10 return x16 end)(), x16))
local x17 = 1; for i = x17, (function() x17 = 3 return 3 end)() do io.write(i, " ") end print("for")
local x18 = 2; local r18 = x18 * 3 + (function() x18 = 5 return 1 end)() * x18 print("nest", r18)
local x19 = 2; local r19 = x19 < (function() x19 = 9 return 5 end)() print("lt", r19)
local x20 = 2; local r20 = x20 > (function() x20 = 9 return 5 end)() print("gt", r20)
local x21 = 2; local y21 = x21 and (function() x21 = 9 return x21 end)() print("and", y21)
local x22 = 2; local y22 = x22 ~= (function() x22 = 9 return 9 end)() print("ne", y22)
local x23 = 6; local y23 = x23 & (function() x23 = 9 return 3 end)() print("band", y23)
local x24 = 6; local y24 = 2 ^ x24 + (function() x24 = 9 return 3 end)() print("pow", y24)
