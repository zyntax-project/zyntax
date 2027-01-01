function put(t) t.v = "s"; t[1] = "e" end
local r = load[[
local t = {5, v = 1}
put(t)
print(t.v, t[1])
local u = {5, 6, v = 1}
return u
]]()
r.v = "x"; r[2] = "y"
print(r.v, r[2])
