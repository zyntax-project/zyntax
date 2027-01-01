-- No method call and no name for the library's table: the metatable is
-- asked for by itself.
local function member(v, k) return v[k] end
local out, source = io.output(), io.input()
print(type(member(out, "write")), member(out, "nothing"))
print(getmetatable(source).__name)
print(coroutine.wrap(function() return member(out, "seek") == member(source, "seek") end)())
