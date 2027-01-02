-- The metatable is first asked for deep in a recursion, in a coroutine,
-- with the collector busy.
local box = { "deep", 1, {} }
local key = "byte"
local function down(n, v)
  local keep = { n, { n } }
  if n == 0 then return v[key](v) end
  return down(n - 1, v) + #keep - 2
end
print(down(15000, box[1]))
local function make(k)
  return coroutine.wrap(function()
    local t = {}
    for i = 1, 3000 do t[i] = { tostring(i), { i } } end
    coroutine.yield(box[1][k] ~= nil)
    collectgarbage()
    return t[3000][1] .. tostring(box[1][k] ~= nil)
  end)
end
local a, b = make("len"), make("nope")
print(a(), b()) print(a(), b())
