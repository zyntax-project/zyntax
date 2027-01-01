-- Metatables of one layout hold handlers of different kinds: one that is
-- a function may store into the table it is called with.
local store = function(t) rawset(t, "n", "s") end
local A = setmetatable({}, {__newindex = {}})
do local t = setmetatable({n = 1}, {__newindex = store}) t.zz = 1 print(t.n .. "") end
local B = setmetatable({}, {__index = {}})
do local t = setmetatable({m = 1}, {__index = function(t) t.m = "s" end}) print(t.zz, t.m .. "") end
local pick = {index = function(t) t.k = "s" end}
local function meta(name) return {[name] = pick.index} end
do local t = setmetatable({k = 1}, meta("__index")) print(t.zz, t.k .. "") end
do local t = setmetatable({k = 1}, meta("__newindex")) t.zz = 1 print(t.k .. "") end
local function any(...) return ... end
do local t = setmetatable({j = 1}, any({__index = function(t) t.j = "s" end})) print(t.zz, t.j .. "") end
do local t = setmetatable({j = 1}, any({__newindex = function(t) rawset(t, "j", "s") end})) t.zz = 1 print(t.j .. "") end
