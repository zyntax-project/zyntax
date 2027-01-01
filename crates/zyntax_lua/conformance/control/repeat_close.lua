-- A repeat's condition runs while the body's variables are still open.
local function closing(name) return setmetatable({}, {__close = function(_, e) print("close", name, e) end}) end
local i = 0
repeat
  local x <close> = closing(i)
  i = i + 1
until (print("cond", i) or i >= 2)
repeat
  local x <close> = closing("break")
  i = i + 1
  if i > 3 then break end
until false
print(i)
print(pcall(function()
  repeat
    local x <close> = closing("raised")
  until error("cond", 0)
end))
local function f()
  repeat
    local x <close> = closing("return")
    do return "value" end
  until true
end
print(f())
print(pcall(function()
  local t
  repeat
    local x <close> = closing("line")
    local n = 1

  until t.x
end))
print(pcall(function()
  local t
  repeat
    local n = 1

  until t.x
end))
