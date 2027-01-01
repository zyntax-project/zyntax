do
  local move = table.move
  local t = {1, 2}
  move({"a", "b"}, 1, 2, 1, t)
  print(t[1], t[2])
end
