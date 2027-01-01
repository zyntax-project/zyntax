-- No method call here: the metatable is asked for by itself.
local meta = getmetatable("x")
local lib = meta.__index
print(type(lib), lib.upper("abc"), lib == getmetatable("y").__index)
local key = "len"
local value = ({ "four" })[1]
print(value[key](value), value.nothing)
meta.__index = function(s, k) return s .. "." .. k end
print(value.field)
