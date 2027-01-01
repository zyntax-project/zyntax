do
  local t = {1, 2}
  pcall(table.insert, t, "x")
  print(t[3], t[1] + 1)
end
