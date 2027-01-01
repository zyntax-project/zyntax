-- os.time reads and writes the fields of its table as an index does.
local reads, writes = {}, {}
local base = {year = 2021, month = 14, day = 3, isdst = false}
local t = setmetatable({}, {
  __index = function(_, k) reads[#reads + 1] = k; return base[k] end,
  __newindex = function(_, k, v) writes[#writes + 1] = k .. "=" .. tostring(v) end,
})
local s = os.time(t)
print(s == os.time{year = 2022, month = 2, day = 3})
print(table.concat(reads, " "))
print(table.concat(writes, " "))
print(next(t))
print(pcall(os.time, setmetatable({}, {__index = function(_, k) error("no " .. k, 0) end})))
print(pcall(os.time, setmetatable({year = 2020}, {__index = {month = "x"}})))
