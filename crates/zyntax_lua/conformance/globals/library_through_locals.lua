-- Locals leading to the globals, the loaded files and a metatable.
local g = _G
g.string.upper = function() return "through _G" end
print(string.upper("a"), ("a"):upper())
g.type = function() return "a type" end
print(type(1))
function g.select() return "selected" end
print(select(2, 1, 2))
local loaded = package.loaded
loaded.math.floor = function() return "loaded" end
print(math.floor(1.5))
loaded._G.tostring = function() return "a string" end
print(tostring(2))
local word = "abc"
local get = getmetatable
local methods = get(word).__index
methods.lower = function() return "method" end
print(word:lower(), string.lower("A"))
do
  local _ENV = _G
  string.rep = function() return "env" end
  function rawlen() return "raw" end
end
print(string.rep("x", 2), rawlen({}))
