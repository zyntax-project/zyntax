do
  local t = {year = 2000, month = 1, day = 1, min = 3.0}
  pcall(os.time, t)
  print(t.min, t.sec)
end
