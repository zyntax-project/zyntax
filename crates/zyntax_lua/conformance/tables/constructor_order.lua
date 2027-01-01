-- The fields of a constructor: made in source order, the last one alone
-- supplying several values, and a positional value over an earlier key.
local function two() return 1, 2 end
local t = {two(), x = 1} print(#t, t.x)
local t = {two(), [10] = 1} print(#t)
local t = {x = 1, two()} print(#t)
local t = {two(), two()} print(#t)
local t = {nil, [1] = "x"} print(t[1])
local k = 2; local t = {"a", "b", [k] = "x", [k + 1] = "y", [2.0] = "z"} print(t[1], t[2], t[3])
local t = {[1] = "x", two()} print(t[1], t[2])
local function va(...) local t = {[3] = "k", ...} print(t[1], t[2], t[3]) end va(7, 8, 9) va(7, 8)
local t = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,[1]="x"} print(t[1])
local t = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,[1]="x",[51]="y"} print(t[1],t[51])
local function id(s, ...) io.write(s, " ") return ... end
local t = {id("a", 1), x = id("b", 2), id("c", 3), [id("k", "y")] = id("d", 4), id("e", 5, 6)}
print(#t, t[1], t[2], t[3], t[4], t.x, t.y)
local mt = {__index = function(_, k) return k end}
local function meta() io.write("m ") return mt end
local t = setmetatable({id("a", 1), x = id("b", 2), id("c", 3, 4)}, meta())
print(#t, t[3], t.x, t.y)
local function key(k, ...) local t = {[k] = "k", ...} return t[1], t[2], t[3] end
print(key(1, "a", "b")) print(key(2.0, "a")) print(key(2, "a", "b", "c")) print(key("z", "a"))
print(pcall(key, nil, 1)) print(pcall(key, 0/0, 1))
do
  local x = 1
  local t = {[x] = (function() x = 2 return "v" end)()} print(t[1], t[2])
  local u = {x, x = x, (function() x = 3 return x end)(), y = x} print(u[1], u.x, u[2], u.y)
end
