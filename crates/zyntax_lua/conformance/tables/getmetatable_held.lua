do local meta = getmetatable
  local t = setmetatable({}, {add = function(n) return n + 1 end, n = 1})
  print(getmetatable(t).add(1))
  meta(t).n = "s"
  print(meta(t).add(1.5), getmetatable(t).n) end
