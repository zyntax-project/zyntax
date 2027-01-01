-- A file's methods and metatable, on values whose type only the run
-- knows, and on one whose methods are never called by name.
local path = os.tmpname()
local held = { io.open(path, "w") }
local f = held[1]
print(io.type(f), f:write("one\n", 2, "\n") == f, f:seek("cur", 0), f:close())
print(io.type(f), pcall(function() return f:read() end))
for line in io.lines(path) do print(line) end
local meta = getmetatable(held[1])
print(meta.__name, meta.__index == getmetatable(io.stdout).__index)
local key = "flush"
print(held[1][key] == io.stdout.flush, held[1].nothing)
os.remove(path)
