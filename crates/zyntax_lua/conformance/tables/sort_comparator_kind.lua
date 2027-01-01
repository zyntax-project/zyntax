-- What is not a function is refused as a comparator, and only when there
-- are elements to compare.
local callable = setmetatable({}, {__call = function(_, a, b) return a < b end})
local function try(t, by)
  local ok, e = pcall(function() table.sort(t, by) end)
  print(ok, ok and #t or (e:gsub("^.-:%d+: ", "")))
end
try({2, 1}, 42)
try({2, 1}, "x")
try({2, 1}, {})
try({2, 1}, callable)
try({2, 1}, false)
try({2, 1}, nil)
try({1}, 42)
try({}, "x")
try(setmetatable({3, 2, 1}, {}), 42)
try(setmetatable({3}, {}), 42)
