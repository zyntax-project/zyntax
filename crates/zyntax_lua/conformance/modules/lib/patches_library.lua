local log = {}
local write = print
print = function(...) write("patched", ...) end
string.upper = function(s) return "U" .. s end
return log
