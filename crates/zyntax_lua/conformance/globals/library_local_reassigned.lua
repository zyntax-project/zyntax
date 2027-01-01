-- A function is the library's only while the local it is read from is.
local s = string
s = {upper = function() return "mine" end}
local upper = s.upper
print(upper("a"), string.upper("a"))
local m = math
local function swap() m = {floor = function() return "swapped" end} end
swap()
local floor = m.floor
print(floor(2.5), math.floor(2.5))
