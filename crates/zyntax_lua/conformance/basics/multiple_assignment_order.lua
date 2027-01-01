-- The targets of a multiple assignment: read in order, stored from the last.
local t = {} t[1], t[1] = 1, 2 print(t[1])
local log = {}
local m = setmetatable({}, {__newindex = function(_, k, v) log[#log+1] = k .. "=" .. tostring(v) end})
m.a, m.b, m.c = 1, 2 print(table.concat(log, " "))
local a, b a, a = 1, 2 print(a)
ga, ga = 1, 2 print(ga)
do local i = 1 local u = {10, 20, 30} local z
u[i], z = (function() i = 2 return "v" end)(), 1 print(u[1], u[2], i) end
do local i = 1 local u = {10, 20, 30}
i, u[i] = i + 1, "w" print(u[1], u[2], i) end
do local i = 1 local u = {10, 20, 30} local function si() i = 3 return 2 end
i, u[i] = si(), "w" print(u[1], u[2], u[3], i) end
do local u = {10, 20, 30} local o = u
u[1], u = (function() u = {"n"} return "v" end)(), 1 print(o[1], u) end
do local u = {10} local o = u local z local n = {"n"}
u[1], z = (function() u = n return "v" end)(), 1 print(o[1], n[1], u == n) end
local function id(s, ...) io.write(s, " ") return ... end
local sh = {x = 1, y = 2}
sh[id("k", "q" .. 1)] = id("v", 5) print(sh.q1)
id("t", sh)[id("k", "x")] = id("v", 5) print(sh.x)
id("t", sh)[id("k", "x")], id("t", sh).y = id("v", 5), id("v", 6) print(sh.x)
