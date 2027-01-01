math.sqrt = function(x) return x + 1 end
print(math.sqrt(4))
local s = "upper"
string[s] = function(x) return "U" .. x end
print(string.upper("a"), ("b"):upper())
rawset(table, "concat", function() return "cc" end)
print(table.concat({1, 2}))
local s = string
s.lower = function() return "alias" end
print(string.lower("A"), ("A"):lower())
_G.string.rep = function() return "through _G" end
print(string.rep("A", 2))
package.loaded.string.reverse = function() return "loaded" end
print(string.reverse("ab"))
require("string").len = function() return "required" end
print(string.len("A"), ("A"):len(), #"A")
for k in pairs(math) do
  if k == "floor" then
    math[k] = function() return "by key" end
  end
end
print(math.floor(1.5))
for _, lib in ipairs{table} do
  lib.unpack = function() return "in a list" end
end
print(table.unpack{1})
function string.trim(v) return (v:gsub("^%s+", "")) end
print(("  a"):trim(), string.trim(" b"))
string.byte = nil
print(pcall(function() return string.byte("a") end))
table.insert = nil
print(pcall(function() table.insert({}, 1) end))
-- A chunk loaded afterwards calls what the program put there.
print(load("return math.sqrt(9), string.upper('c'), ('d'):upper()")())
-- The library's own functions are read before they are replaced.
local max = math.max
math.max = function(...) return max(...) * 2 end
print(math.max(1, 5), max(1, 5))
