-- The length of a string and the byte of one, read in place.
local function show(...)
  local out = table.pack(...)
  for i = 1, out.n do out[i] = tostring(out[i]) end
  print(out.n, table.concat(out, " "))
end

local subjects = { "", "a", "ab", "hello", "h\0llo", "\255\254\128", "é☃", ("x"):rep(300), tostring(12345) .. "z" }
for _, s in ipairs(subjects) do
  show(#s, s:len(), string.len(s), #(s .. s), #(s .. 42), #tostring(#s))
  for _, i in ipairs({ -400, -301, -300, -3, -2, -1, 0, 1, 2, 3, 5, 6, 300, 301, 400 }) do
    show(i, string.byte(s, i))
    show(i, (string.byte(s, i)))
  end
  show(string.byte(s))
  show(string.byte(s, 1, -1))
  show(string.byte(s, 2, 3))
  show(string.byte(s, -3, -2))
  show(string.byte(s, 1, 1), string.byte(s, 2, 2))
  show(select("#", string.byte(s, 1000)))
  show(select("#", string.byte(s, 1)))
  show(s:byte(1), s:byte(-1), s:byte(#s), s:byte(#s + 1))
end

-- A byte as a value in arithmetic, as a key, in a table constructor.
local text = "the quick brown fox"
local sum, counts = 0, {}
for i = 1, #text do
  local c = string.byte(text, i)
  sum = sum + c
  counts[c] = (counts[c] or 0) + 1
end
print(sum, counts[32], counts[111], counts[0])
local packed = { string.byte(text, 1, 5) }
print(#packed, packed[1], packed[5])
local a, b, c = string.byte("ab", 1)
print(a, b, c)
local x, y = string.byte("", 1)
print(x, y)
local ok, err = pcall(function() return string.byte("abc", 1) + string.byte("abc", 9) end)
print(ok, (tostring(err):gsub("^.-:(%d+): ", "L%1: ")))
print(string.byte("A") == 65, string.byte("A", 1) == 65, ("A"):byte() == 65)

-- Lengths of strings made in several ways.
local pieces = {}
for i = 0, 12 do pieces[#pieces + 1] = ("w"):rep(i) .. tostring(i) end
local total = 0
for _, p in ipairs(pieces) do total = total + #p end
print(total, #table.concat(pieces, ","), #string.format("%5d|%-5s|", 42, "ab"))
local n = 0
for tok in ("a bb ccc dddd"):gmatch("%S+") do n = n + #tok end
print(n)

-- Strings that are bytes, not text.
local bytes = string.char(0, 200, 255, 10)
print(#bytes, string.byte(bytes, 1, -1))
print(#"\u{10FFFF}", utf8.len("é☃"), #utf8.char(8364))

-- The byte of a string as an integer or nil, in the places that read one.
local function classify(s, i)
  local c = s:byte(i)
  if c == nil then return "none" end
  if c >= 48 and c <= 57 then return "digit" end
  if c == 32 then return "space" end
  return "other"
end
print(classify("a1 ", 1), classify("a1 ", 2), classify("a1 ", 3), classify("a1 ", 4), classify("", 1))
local s = "Hello, World"
local upper, lower = 0, 0
for i = 1, #s + 2 do
  local c = string.byte(s, i)
  if c and c >= 65 and c <= 90 then upper = upper + 1 elseif c and c >= 97 and c <= 122 then lower = lower + 1 end
end
print(upper, lower)
print(string.byte(s, 1) == 72, string.byte(s, 99) == nil, string.byte(s, 1) ~= string.byte(s, 2))
print(string.byte(s, 1) + string.byte(s, 2), string.byte(s, 1) * 2, -string.byte(s, 1), string.byte(s, 1) // 7)
print("[" .. string.byte(s, 1) .. "]", (string.byte(s, 1) or 0) + (string.byte(s, 99) or 0))
print(math.max(string.byte(s, 1), string.byte(s, 2)), string.char(string.byte(s, 1)))
for _, f in ipairs({
  function() return string.byte(s, 99) + 1 end,
  function() return -string.byte(s, 99) end,
  function() return string.byte(s, 99) < 1 end,
  function() return "x" .. string.byte(s, 99) end,
  function() return #string.byte(s, 1) end,
}) do
  local ok, err = pcall(f)
  print(ok, (tostring(err):gsub("^.-:(%d+): ", "L%1: ")))
end
local t = {}
t[string.byte(s, 1)] = "H"
t[string.byte(s, 2)] = "e"
print(t[72], t[101], next(t) ~= nil)
-- A string library the program replaced.
do
  local string = { byte = function(x, i) return "mine", x, i end }
  print(string.byte("abc", 2))
  local v = string.byte("abc", 2)
  print(v)
end
local mt = getmetatable("")
print(mt.__index == string, ("abc"):byte(2), ("abc").byte("abc", 3))
local any = ({ "abc", 12 })[1]
print(any:byte(1), any:byte(-1), any:len(), #any)

-- Order comparisons of a byte, which may be nil.
local word = "az"
print(string.byte(word, 1) < string.byte(word, 2), string.byte(word, 1) <= 97, 97 >= string.byte(word, 1))
print(string.byte(word, 2) > 100, 100 > string.byte(word, 2), string.byte(word, 1) >= string.byte(word, 1))
for _, f in ipairs({
  function() return 1 < string.byte(word, 9) end,
  function() return string.byte(word, 9) >= 1 end,
  function() return string.byte(word, 9) > 1 end,
  function() return string.byte(word, 9) < string.byte(word, 8) end,
  function() return string.byte(word, 1) < string.byte(word, 8) end,
}) do
  local ok, err = pcall(f)
  print(ok, (tostring(err):gsub("^.-:(%d+): ", "L%1: ")))
end
local digits = 0
for i = 1, 40 do
  local c = ("x9 8y07 z6"):byte(i)
  if c and c >= 48 and c <= 57 then digits = digits + 1 end
end
print(digits)

-- A byte read straight from an integer: the order its parts are made in,
-- an alias of the function, and a position that is not an integer.
local order = {}
local function subject() order[#order + 1] = "s"; return "xyz" end
local function position() order[#order + 1] = "i"; return 2 end
print(string.byte(subject(), position()), (("xyz"):byte(position())), table.concat(order))
local sbyte = string.byte
print(sbyte("abc", 2), sbyte("abc", 9), (sbyte("abc", -1)), sbyte("abc"))
print(string.byte("abc", 2.0), string.byte("abc", "2"), pcall(string.byte, "abc", 1.5))
local count = 0
local line = "hello world, hello there"
for i = 1, #line do
  if line:byte(i) == 111 then count = count + 1 end
  if string.byte(line, i) == string.byte("l") then count = count + 10 end
end
print(count)
local back = {}
for i = #line, #line - 3, -1 do back[#back + 1] = line:byte(i) end
print(table.concat(back, ","), line:byte(#line + 1) == nil, line:byte(-#line) == 104, line:byte(-#line - 1))
local function third(s) return s:byte(3) end
local ok, err = pcall(third, nil)
print(third("ab"), third("abc"), ok, (tostring(err):gsub("^.-:(%d+): ", "L%1: ")))
