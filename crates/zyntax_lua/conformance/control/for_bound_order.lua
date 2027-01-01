-- A loop's bounds are all evaluated, then converted: of an integer loop
-- the step first, of a float loop the limit, the step and the start.
local function note(x) io.write("<", tostring(x), "> ") return x end
local t = {x = 1}
t.x = "s"
print(pcall(function() for i = note(t.x), note(2), note(0.5) do end end))
print(pcall(function() for i = note(t.x), note(t.x), 0.5 do end end))
print(pcall(function() for i = 1.5, note(2), note(t.x) do end end))
print(pcall(function() for i = note(t.x), 2.5, note(t.x) do end end))
print(pcall(function() for i = t.x, t.x, 0.5 do end end))
print(pcall(function() for i = t.x, 2, 0.5 do end end))
print(pcall(function() for i = 1.5, 3, t.x do end end))
local zero = 0
print(pcall(function() for i = 1, t.x, zero do end end))
print(pcall(function() for i = 1, t.x, 0 do end end))
t.x = 1.5
for i = t.x, 3, 0.5 do io.write(i, " ") end
for i = 3.0, t.x, -1 do io.write(i, " ") end
for i = 1, t.x + 2 do io.write(i, " ") end
print()
