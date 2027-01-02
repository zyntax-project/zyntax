local log = {}
local function res(n) return setmetatable({}, { __close = function(_, e) log[#log + 1] = n .. ":" .. tostring(e) end }) end
local function run(v) local a <close> = res("a") local b <close> = res("b") return v.sub(v, 1, 2) end
print(pcall(run, "hello"), pcall(run, 5))
print(table.concat(log, " "))
