do local get = rawget
  local t = {f = function(n) return n + 1 end}
  print(t.f(1))
  local f = get(t, "f")
  print(pcall(f, "a"), f(1.5)) end
