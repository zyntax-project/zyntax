local write = io.write
local name = "print"
_G[name] = function(x) write("<", x, ">\n") end
print("a")
name = "math"
_G[name] = {floor = function() return "mine" end}
print(math.floor(2.5))
