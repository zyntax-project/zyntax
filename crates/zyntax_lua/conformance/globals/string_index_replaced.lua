local upper = string.upper
getmetatable("").__index = {
  upper = function(s) return "<" .. upper(s) .. ">" end,
}
print(("abc"):upper(), string.upper("abc"))
local s = "xyz"
print(s:upper())
print(pcall(function() return s:lower() end))
