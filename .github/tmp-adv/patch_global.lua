local g = _G
g["str" .. "ing"].shout = function(s, n) return s .. ("!"):rep(n) end
local vals = { "a", "b", 3 }
for i = 1, 2 do local v = vals[i]; print(v:shout(i)) end
print(pcall(function() return vals[3]:shout(1) end))
