do
  local set = rawset
  local t = {v = 1}
  set(t, "v", "x")
  print(t.v)
end
