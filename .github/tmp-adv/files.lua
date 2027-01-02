local p = os.tmpname()
local hs = {}
for i = 1, 3 do hs[i] = assert(io.open(p, i == 1 and "w" or "r")) end
local w = hs[1]
w:write("l1\nl2\n", 3.5, " ", 42, "\n") w:close()
local function m(f, k, ...) return f[k](f, ...) end
print(m(hs[2], "read", "l"), m(hs[2], "read", "n"), m(hs[2], "read", "L"))
print(m(hs[3], "seek", "end"), m(hs[3], "read", 1), m(hs[3], "seek", "set", 1), m(hs[3], "read", 1))
for l in hs[3]:lines() do io.write("[", l, "]") end print()
print((tostring(hs[2]):gsub("0x%x+", "P")), io.type(hs[1]), io.type(5))
print(hs[2]:close(), pcall(m, hs[2], "read", "l"))
hs[3]:close()
local n = 0 for _ in io.lines(p) do n = n + 1 end print(n)
print(io.open("/nonexistent/x"))
os.remove(p)
