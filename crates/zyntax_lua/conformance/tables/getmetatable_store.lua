-- A store through `getmetatable(t)` reaches the metatable, whether `t`
-- was given it before or after in the text.
local function rename(t) getmetatable(t).name = 7 end
local class = {name = "c"}
local t = setmetatable({}, class)
print(class.name .. "")
rename(t)
print(class.name + 1)
getmetatable(t).name = "d"
print(getmetatable(t).name, class.name)
