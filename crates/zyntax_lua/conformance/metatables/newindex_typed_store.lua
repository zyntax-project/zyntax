local function try(name, f) print(name, pcall(f)) end
try("func handler keeps value", function()
  local t = setmetatable({}, {__newindex = function(t, k, v) v.x = "s" end})
  local o = {x = 1}
  t.a = o
  return o.x, t.a
end)
try("table handler", function()
  local store = {v = 1}
  local p = setmetatable({}, {__newindex = store})
  p.v = "str"
  return store.v, p.v
end)
try("chain", function()
  local last = {v = 1.5}
  local mid = setmetatable({}, {__newindex = last})
  local p = setmetatable({}, {__newindex = mid})
  p.v = {1}
  return type(last.v), mid.v, p.v
end)
try("element", function()
  local store = {1, 2, 3}
  local p = setmetatable({}, {__newindex = store})
  p[2] = "two"
  for i = 1, 3 do p[i] = i * 1.5 end
  return store[1], store[2], store[3], p[2]
end)
try("computed key", function()
  local store = {v = 1, w = 2}
  local p = setmetatable({}, {__newindex = store})
  for _, k in ipairs{"v", "w", "z"} do p[k] = k .. "!" end
  return store.v, store.w, store.z
end)
