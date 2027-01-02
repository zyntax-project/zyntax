local names = { "str" .. "ing", "i" .. "o" }
local s, i = require(names[1]), require(names[2])
local x = ({ "x" })[1]
print(getmetatable(x).__index == s, s == string, package.loaded[names[1]] == s)
print(s.rep("ab", 2), type(i.stdout), getmetatable(i.stdout).__index ~= nil)
