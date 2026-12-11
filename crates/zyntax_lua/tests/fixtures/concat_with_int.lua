local C = setmetatable({}, {__concat = function(a, b)
  local function name(x) return type(x) == "table" and "C" or (math.type(x) or type(x)) .. ":" .. tostring(x) end
  return name(a) .. "|" .. name(b)
end})
local vals = { "ab", 1, 2.5, -0.0, math.maxinteger, 1e100, "é☃", "", "a\0b", C }
local ints = { 0, 7, 99, 100, 999, 1000, 123456, -1, -9, -10, -1000, math.maxinteger, math.mininteger }
local function show(...)
  local out = table.pack(...)
  for i = 1, out.n do out[i] = tostring(out[i]):gsub('^.-:(%d+): ', 'L%1: ') end
  print(table.unpack(out, 1, out.n))
end
for i, v in ipairs(vals) do
  for _, n in ipairs(ints) do
    show(i, pcall(function() return v .. n end))
    show(i, pcall(function() return v .. tostring(n) end))
  end
end
local missing = {}
for _, f in ipairs({
  function() local t = {} return t.x .. 5 end,
  function() local t = {} return t.x .. tostring(5) end,
  function() local t = {} return t .. 5 end,
  function() return true .. 5 end,
  function() return print .. tostring(5) end,
  function() local t = {} local n = 3 return t.name .. n end,
}) do show(pcall(f)) end

local words = { "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta" }
local parts = {}
for i = 0, 40 do
  parts[#parts + 1] = words[i % 8 + 1] .. tostring(i % 100)
  parts[#parts + 1] = words[i % 8 + 1] .. (i * 37 - 500)
  parts[#parts + 1] = words[i % 8 + 1] .. (#words + i)
end
print(table.concat(parts, " "))

-- Other shapes of the right operand.
local w = words[3]
local n = 12
print(w .. n .. "x", w .. (n + 1) .. n, w .. -n, w .. (n // 5), w .. n % 5)
print(w .. tostring(n, "extra"), w .. (tostring(n)), w .. tostring(n * 1.5), w .. tostring(n // 1))
print(w .. #words, w .. select("#", 1, 2, 3), w .. math.floor(3.7), w .. math.tointeger(8.0))
do
  local tostring = function(x) return "<" .. x .. ">" end
  print(w .. tostring(n), w .. tostring(5))
end
print(#(w .. n), (w .. n):upper(), (w .. n) == "gamma12", w .. n == "gamma12")

-- Equal joins are equal keys, and one object.
local seen = {}
for i = 1, 300 do
  local k = words[i % 8 + 1] .. (i % 50)
  seen[k] = (seen[k] or 0) + 1
end
local keys = {}
for k, c in pairs(seen) do keys[#keys + 1] = k .. "=" .. c end
table.sort(keys)
print(#keys, keys[1], keys[#keys], rawequal(words[1] .. 42, words[1] .. 42))

-- A value that is a number, not a string, on the left.
local nums = { 1, 2.5, -3, 1e15 }
for _, x in ipairs(nums) do print(x .. 5, x .. tostring(5), x .. -5) end
