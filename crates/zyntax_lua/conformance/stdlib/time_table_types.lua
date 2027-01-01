local function try(name, f) print(name, pcall(f)) end
try("date", function()
  local t = {year = 2000, month = 13, day = 40, hour = 25}
  os.time(t)
  return t.min, t.wday, t.month, t.year, t.isdst, t.sec, t.yday, t.day, t.hour
end)
try("date strings", function()
  local t = {year = "2020", month = "2", day = "3", isdst = false}
  local s = os.time(t)
  return s == os.time{year = 2020, month = 2, day = 3}, t.year + 1, math.type(t.year)
end)
try("date floats", function()
  local t = {year = 2020.0, month = 2.0, day = 3.0, hour = nil}
  os.time(t)
  return t.year, t.month, t.hour
end)
try("date meta", function()
  local t = setmetatable({year = 2020, month = 1}, {__index = {day = 9}})
  os.time(t)
  return t.day, rawget(t, "day"), t.min
end)
try("date store", function()
  local t = {year = 2020, month = 1, day = 1}
  local s = os.time(t)
  t.day = "x"
  return s ~= nil, t.day, t.yday
end)
