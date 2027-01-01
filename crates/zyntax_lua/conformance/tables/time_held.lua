do
  local time = os.time
  local t = {year = 2000, month = 1, day = 1, min = "3", isdst = "no"}
  time(t)
  print(t.min, t.isdst, t.sec)
end
