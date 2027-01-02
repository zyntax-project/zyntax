local v = ({ "v" })[1]
local mt = getmetatable(v)
mt.__add = function(a, b) return tostring(a) .. "+" .. tostring(b) end
print(v + 1, 1 + v)
mt.__call = function(s, ...) return s, select("#", ...) end
print(v(1, 2, 3))
mt.__index = function(s, k) if type(k) == "number" then return k * 2 end return nil end
print(v[21], v.len, pcall(function() return v:len() end))
