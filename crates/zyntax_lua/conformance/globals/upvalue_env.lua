-- The globals table is the upvalue `_ENV` of a function that reads a
-- global, and a store into it there is one into the globals.
local function size(s) return math.abs(s) end
for i = 1, 3 do
  local name, v = debug.getupvalue(size, i)
  if name == "_ENV" then
    print(v == _G)
    v.math = {abs = function() return "mine" end}
  end
end
print(size(-1))
-- A metatable passed on through `...` may be that of strings.
local function set(...) debug.setmetatable(...) end
set("", {__index = function(_, k) return function() return "other " .. k end end})
print(("abc"):upper())
