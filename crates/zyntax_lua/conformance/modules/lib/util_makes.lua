local M = {}
function M.f(t) t.v = "s"; t[1] = "e" end
function M.make() return {5, v = 1, f = function(n) return n + 1 end}, function(t) return t.v, t[1] end end
return M
