do
  local insert = table.insert
  local t = {1, 2}
  insert(t, "x")
  local s = 0
  for i = 1, #t do s = s .. tostring(t[i]) end
  print(t[3], s)
end
