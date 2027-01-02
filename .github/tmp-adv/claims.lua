-- First calls of hot loops from every kind of frame.
local out = {}
local function a(n) local s = 0 for i = 1, 30000 do s = (s * 7 + i * n) % 99991 end return s end
local function b(n) local s = 1.5 for i = 1, 30000 do s = s + i / n end return s end
local function c(t) for i = 1, 20000 do t[i] = i * 2 end return #t end
local function d(n) for i = 1, 40000 do if i == 39999 then error("at " .. n) end end end
local function e(n) local s = "" for i = 1, 20000 do if i % 1000 == 0 then s = s .. (i % 7) end end return s .. n end
local function f(n) if n == 0 then return 0 end local s = 0 for i = 1, 20000 do s = s + i % n end return s + f(n - 1) end
local function g(x) local s = x for i = 1, 20000 do s = s * 3 end return s end
local function h() for i = 1, 20000 do if i % 9999 == 0 then coroutine.yield(i) end end return "end" end
out[1] = coroutine.wrap(function() return a(3) end)()
out[2] = string.format("%.6f", b(3)) out[3] = c({})
out[4] = select(2, pcall(d, 7)) out[5] = e(5) out[6] = f(5) out[7] = g(3)
local co = coroutine.wrap(h) out[8] = co() + co() out[9] = co()
out[10] = math.type(g(2)) .. math.type(g(0.5))
out[4] = out[4]:gsub("^.*:(%d+:)", "%1")
for i = 1, 10 do print(out[i]) end
