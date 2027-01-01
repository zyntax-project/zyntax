local function read(v, k) return v[k] end
local co = coroutine.wrap(function() local f = read("abc", "rep"); coroutine.yield(f("ab", 3)); return read("x", "y") end)
print(co(), co())
local ok, e = pcall(read, nil, "x") print(ok)
