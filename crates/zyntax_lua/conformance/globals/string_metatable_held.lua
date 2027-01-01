local word = "hello"
local meta = getmetatable(word)
local methods = meta.__index
meta.__index = function(s, k)
  if math.type(k) == "integer" then return methods.sub(s, k, k) end
  return methods[k] or function() return "no " .. k end
end
print(word[2], ("abc")[1], word:upper(), word:trim())
meta.__index = nil
print(pcall(function() return word:upper() end))
