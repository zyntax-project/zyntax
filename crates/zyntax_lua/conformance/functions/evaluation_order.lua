-- As evaluation_order_chunk.lua, for locals of blocks, upvalues and globals.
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
do local i = 1; local t = {10, 20}; t[i] = (function() i = 2; return 5 end)() print("store", t[1], t[2]) end
do local t = {10}; local u = {20}; local o = t; t[1] = (function() t = u; return 5 end)() print("storeobj", o[1], u[1]) end
do local i = 1; local t = {10, 20}; print("idx", t[(function() t = {7,8}; return 2 end)()]) end
do local fn = function(x) return "old" .. x end; print("callee", fn((function() fn = function() return "new" end return 1 end)())) end
do local o = {n="o"} function o:m(x) return self.n .. x end; print("recv", o:m((function() o = {n="p", m=function() return "bad" end} return 1 end)())) end
do local x = 1; local r = -x + (function() x = 5 return 1 end)() print("neg", r) end
do local x = 1; local r = (x) + (function() x = 5 return 1 end)() print("paren", r) end
do local x = "p"; local r = x .. (function() x = "q" return "z" end)() print("cat", r) end
do local x = "p"; local r = x == (function() x = "z" return "z" end)() print("eq", r) end
do local x = 1 local function up() local function w() x = x + 10 return 1 end return x + w() end print("upv", up(), x) end
gx = 1; do local r = gx + (function() gx = 10 return 1 end)() print("glob", r) end
do local x = 1; local a, b, c = x, (function() x = 2 return x end)(), x print("local", a, b, c) end
do local x = 1; local a, b, c; a, b, c = x, (function() x = 2 return x end)(), x print("assign", a, b, c) end
do local x = 1; local t = {x, (function() x = 2 return x end)(), x, k = x, [x] = x, z = (function() x = 3 return 3 end)(), w = x} print("ctor", t[1], t[2], t[3], t.k, t.z, t.w) end
do local x = 1; local function v(...) return ... end print("va", v(x, (function() x = 2 return x end)(), x)) end
do local x = 1; local function v() return x, (function() x = 2 return x end)(), x end print("ret", v()) end
do local x = 1; print("max", math.max(x, (function() x = 9 return 0 end)()), string.format("%d %d %d", x, (function() x = 10 return x end)(), x)) end
do local x = 1; for i = x, (function() x = 3 return 3 end)() do io.write(i, " ") end print("for") end
do local x = 2; local r = x * 3 + (function() x = 5 return 1 end)() * x print("nest", r) end
do local x = 2; local r = x < (function() x = 9 return 5 end)() print("lt", r) end
do local x = 2; local r = x > (function() x = 9 return 5 end)() print("gt", r) end
do local x = 2; local y = x and (function() x = 9 return x end)() print("and", y) end
do local x = 2; local y = x ~= (function() x = 9 return 9 end)() print("ne", y) end
do local x = 6; local y = x & (function() x = 9 return 3 end)() print("band", y) end
do local x = 6; local y = 2 ^ x + (function() x = 9 return 3 end)() print("pow", y) end
gs = "p" local r = gs .. (function() gs = "q" return "z" end)() print("cat", r)
gi = 1 gt = {10,20} print("idx", gt[(function() gt = {7,8} return 2 end)()])
gi = 1 gt = {10,20} do local o = gt gt[gi] = (function() gi = 2 gt = {7,8} return 5 end)() print("st", o[1], o[2], gt[1], gt[2]) end
gi = 1 print("cmp", gi < (function() gi = 9 return 5 end)(), gi > (function() gi = 1 return 5 end)())
gf = function(x) return "old" .. x end print("callee", gf((function() gf = print return 1 end)()))
go = {n = "o", m = function(s, x) return s.n .. x end} print("recv", go:m((function() go = {n = "p", m = function() return "bad" end} return 1 end)()))
gi = 1 print("args", gi, (function() gi = 2 return gi end)(), gi)
local function up()
  local s, i, t = "p", 1, {10, 20}
  return (function()
    local r = s .. (function() s = "q" return "z" end)()
    local a = t[(function() t = {7, 8} return 2 end)()]
    local ot = t
    t[i] = (function() i = 2 t = {0, 0} return 5 end)()
    local st = ot[1] .. "," .. ot[2] .. "," .. t[1] .. "," .. t[2]
    i = 1
    local c = i < (function() i = 9 return 5 end)()
    local ut = {}
    return r, a, st, c
  end)()
end
print("upv", up())
do local u, o = {}, nil; o = u; (function() u.x = (function() u = {} return 1 end)() end)() print("upvx", o.x, u.x) end
do local o = {k = {1, 2}}; local p = o; print("field", o.k[(function() o = {k = {5, 6}} return 1 end)()]) end
local function why(ok, e) return ok, (tostring(e):gsub("^.-:%d+: ", "")) end
-- An upvalue's table is read between the key and the value of a store.
do
  local t, old, new = {}, {}, {}
  t = old;
  (function() t[(function() t = new return 1 end)()] = "v" end)()
  print("upv store", old[1], new[1])
  t = old;
  (function() t[(function() t = new return 2 end)()] = (function() t = {} return "w" end)() end)()
  print("upv store", old[2], new[2], t[2])
  t = old
  local x;
  (function() t[(function() t = new return 3 end)()], x = "y", "z" end)()
  print("upv store", old[3], new[3], x)
  t = nil
  print(why(pcall(function() t[(function() t = new return 4 end)()] = "n" end)), new[4])
  print(why(pcall(function() t[(function() t = nil end)()] = "n" end)))
end
-- Of two operands that raise, the first one to run does.
do
  local zero, none = 0, nil
  print(why(pcall(function() return (0 .. none) > (none < "7") end)))
  print(why(pcall(function() return (1 // zero) >= (-none) end)))
  print(why(pcall(function() return (1 % zero) < (~1.5) end)))
end
