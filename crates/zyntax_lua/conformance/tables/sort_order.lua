-- The comparisons are the reference's, in its order: what an error is
-- about, how often a comparator runs and where equal elements end.
print(pcall(table.sort, {1, "x", 2}))
print(pcall(table.sort, {"a", 1}))
print(pcall(table.sort, {3, 2, {}, 1}))
local function run(n, keys)
  local t = {}
  for i = 1, n do t[i] = {k = (i * 7919) % keys, i = i} end
  local calls = 0
  table.sort(t, function(a, b)
    calls = calls + 1
    return a.k < b.k
  end)
  local out = {}
  for i = 1, n do out[i] = t[i].i end
  return calls, table.concat(out, " ")
end
for n = 0, 6 do print(run(n, 2)) end
print(run(10, 3))
print(run(37, 5))
print(run(90, 7))
local function by(name)
  return function(a, b) return a[name] < b[name] end
end
local words = {}
for w in ("the quick brown fox jumps over the lazy dog and runs off"):gmatch("%a+") do
  words[#words + 1] = {size = #w, word = w}
end
for _, key in ipairs {"word", "size"} do
  table.sort(words, by(key))
  local line = {}
  for i, w in ipairs(words) do line[i] = w.word end
  print(table.concat(line, " "))
end
-- An error in the comparator ends the sort at once.
local calls = 0
print(pcall(table.sort, {5, 4, 3, 2, 1}, function(a, b)
  calls = calls + 1
  if calls == 3 then error("stop", 0) end
  return a < b
end))
print(calls)
print(pcall(table.sort, {1, 2, 3, 4, 5, 6}, function() return true end))
-- With a metatable the elements are read through it.
local proxied = setmetatable({}, {
  __len = function() return 5 end,
  __index = function(_, i) return {k = i % 2, i = i} end,
  __newindex = function(t, i, v) rawset(t, i, v) end,
})
table.sort(proxied, function(a, b) return a.k < b.k end)
for i = 1, 5 do io.write(proxied[i].i, " ") end print()
