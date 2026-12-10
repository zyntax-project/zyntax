-- Equal short strings built by concatenation and by pattern captures,
-- kept as keys and values, through table churn and collections.
local words = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"}
local parts = {}
for i = 0, 39999 do parts[#parts + 1] = words[i % 8 + 1] .. tostring(i % 100) end
local text = table.concat(parts, " ")
local counts, order = {}, {}
for tok in string.gmatch(text, "[^ ]+") do
  local c = counts[tok]
  if c == nil then order[#order + 1] = tok; c = 0 end
  counts[tok] = c + 1
end
print(#parts, #order, counts.alpha0, counts.theta99, counts["beta1"])

-- More distinct values than the table holds, then a collection.
local keep = {}
for i = 1, 20000 do keep[i] = "k" .. (10000 + i) end
collectgarbage()
local same, longest = 0, 0
for i = 1, 20000 do
  if keep[i] == "k" .. (10000 + i) then same = same + 1 end
  longest = math.max(longest, #keep[i])
end
print(same, longest, keep[1], keep[20000])

-- The first values still answer after the churn and the collection.
print(parts[1], parts[40000], counts.alpha0 == 200, order[1], order[200])
local fresh = "alpha" .. tostring(0)
print(fresh == parts[1], fresh == order[1], counts[fresh])

-- Captures and a match that is used as a key and as text.
local pairs_seen = {}
for k, v in string.gmatch("aa=11, bb=22, aa=33, cc=44, bb=55", "(%w+)=(%w+)") do
  pairs_seen[k] = (pairs_seen[k] or "") .. v .. ";"
end
print(pairs_seen.aa, pairs_seen.bb, pairs_seen.cc)
local a, b = string.match("left:right", "(%a+):(%a+)")
local c, d = string.match("left:right", "(%a+):(%a+)")
print(a .. b, c .. d, a == c, b == d, #a, #b)

-- Equal values stay equal as keys and in the standard library.
local set = {}
for i = 1, 3000 do set["w" .. (i % 50) .. "x"] = i end
local n = 0
for _ in pairs(set) do n = n + 1 end
print(n, set.w7x, set["w49x"], ("w" .. 7 .. "x"):upper(), #("w" .. 7 .. "x"))
