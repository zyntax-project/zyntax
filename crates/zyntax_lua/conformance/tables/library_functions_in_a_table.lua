do
  local api = {add = table.insert, put = rawset}
  local t = {1, v = 2}
  api.add(t, "s")
  api.put(t, "v", "w")
  print(t[2], t.v)
end
