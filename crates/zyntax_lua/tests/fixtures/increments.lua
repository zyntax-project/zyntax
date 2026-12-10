-- t[k] = (t[k] or 0) + c on string keys: counting, and every case the
-- single lookup leaves to the statement as written.
local function show(t)
  local keys = {}
  for k in pairs(t) do keys[#keys + 1] = tostring(k) end
  table.sort(keys)
  local out = {}
  for _, k in ipairs(keys) do out[#out + 1] = k .. "=" .. tostring(t[k]) .. ":" .. math.type(t[k] or 0) end
  return table.concat(out, " ")
end
local function str(s) return (s:gsub("^[^:]*:%d+: ", "")) end

-- plain counting, new and existing keys
local counts = {}
for _, w in ipairs({"a", "b", "a", "c", "b", "a"}) do counts[w] = (counts[w] or 0) + 1 end
print(show(counts))
-- no `or`, key present
local present = {x = 1, y = 5}
local key = "y"
present[key] = present[key] + 3
print(show(present))
-- absent without `or`: the error is the one the plain statement gives
print(str(select(2, pcall(function() local t, k = {}, "nope"; t[k] = t[k] + 1 end))))
-- metatable with __index: the default is read through it
local with_index = setmetatable({}, {__index = function() return 10 end})
local k1 = "z"
with_index[k1] = (with_index[k1] or 0) + 1
print(rawget(with_index, "z"))
-- __newindex sees the store
local seen = {}
local with_newindex = setmetatable({}, {__newindex = function(t, k, v) seen[#seen + 1] = k .. "=" .. v; rawset(t, k, v) end})
local k2 = "n"
with_newindex[k2] = (with_newindex[k2] or 0) + 1
with_newindex[k2] = (with_newindex[k2] or 0) + 1
print(table.concat(seen, ","), rawget(with_newindex, "n"))
-- a float, a numeric string, a boolean
local mixed = {f = 1.5, s = "10", b = true}
for _, k in ipairs({"f", "s"}) do mixed[k] = (mixed[k] or 0) + 1 end
print(mixed.f, math.type(mixed.f), mixed.s, math.type(mixed.s))
local kb = "b"
print(str(select(2, pcall(function() mixed[kb] = (mixed[kb] or 0) + 1 end))))
-- wrap around
local big = {m = math.maxinteger}
local km = "m"
big[km] = (big[km] or 0) + 1
print(big.m == math.mininteger)
-- a key removed and counted again
local gone = {g = 4}
local kg = "g"
gone[kg] = nil
gone[kg] = (gone[kg] or 0) + 1
print(show(gone))
-- a string receiver and a nil receiver: the plain statement's error
local r = "text"
local kr = "k"
print(str(select(2, pcall(function() r[kr] = (r[kr] or 0) + 1 end))))
local nilr
print(str(select(2, pcall(function() nilr[kr] = (nilr[kr] or 0) + 1 end))))
-- an upvalue table and key
local up = {}
local ku = "u"
local function bump() up[ku] = (up[ku] or 0) + 2 end
bump(); bump(); bump()
print(show(up))
-- a shaped record
local rec = {x = 1, y = 2}
local kx = "x"
rec[kx] = (rec[kx] or 0) + 10
print(rec.x, rec.y)
-- numeric keys and keys that look like numbers
local nums = {}
local kn = 3
nums[kn] = (nums[kn] or 0) + 1
local ks = "3"
nums[ks] = (nums[ks] or 0) + 1
nums[ks] = (nums[ks] or 0) + 1
print(show(nums))
-- many keys, then reads
local many = {}
for i = 1, 1000 do local k = "k" .. (i % 37); many[k] = (many[k] or 0) + i end
local sum = 0
for _, v in pairs(many) do sum = sum + v end
print(sum, many.k0, many.k36)
-- a weak table
local weak = setmetatable({}, {__mode = "k"})
local kw = "w"
weak[kw] = (weak[kw] or 0) + 1
weak[kw] = (weak[kw] or 0) + 1
print(weak.w)
-- delta forms
local d = {}
local kd = "d"
d[kd] = (d[kd] or 0) + 0x10
d[kd] = (d[kd] or 0) + 2.5
print(d.d, math.type(d.d))
-- values past the shared small integers, with many keys and rounds
local hot = {}
local kh = "h"
for _ = 1, 20000 do hot[kh] = (hot[kh] or 0) + 1 end
print(hot.h)
local grown = {}
for _ = 1, 1500 do
  for i = 1, 50 do
    local k = "n" .. i
    grown[k] = (grown[k] or 0) + 1
  end
end
local total = 0
for _, v in pairs(grown) do total = total + v end
print(total, grown.n1, grown.n50)
