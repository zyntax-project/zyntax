do
  local set = rawset
  local t = {1, 2}
  set(t, 1, "x")
  print(t[1])
end
