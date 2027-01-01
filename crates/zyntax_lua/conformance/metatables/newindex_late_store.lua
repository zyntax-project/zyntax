local function try(name, f) print(name, pcall(f)) end
try("insert", function()
  local store = {n = 1}
  local p = setmetatable({}, {__newindex = store})
  table.insert(p, "x")
  return store[1], rawlen(p), #p
end)
try("rawset", function()
  local store = {v = 1}
  local p = setmetatable({}, {__newindex = store})
  rawset(p, "v", "raw")
  return store.v + 1, p.v
end)
try("method", function()
  local store = {f = 1}
  local p = setmetatable({}, {__newindex = store})
  function p.f() return "called" end
  return store.f(), p.f
end)
try("unknown metatable", function()
  local store = {v = 1}
  local metas = {{__newindex = store}, {}}
  local p = {}
  setmetatable(p, metas[1])
  p.v = "str"
  return store.v, p.v
end)
try("class later", function()
  local store = {v = 1}
  local mt = {}
  local p = setmetatable({}, mt)
  mt.__newindex = store
  p.v = "str"
  return store.v, p.v
end)
try("metatable field", function()
  local store = {v = 1}
  local p = setmetatable({}, {__newindex = (function() return store end)()})
  p.v = false
  return store.v, p.v
end)
