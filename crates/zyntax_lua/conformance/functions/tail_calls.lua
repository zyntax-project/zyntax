-- A tail call gives up its frame: any number of them in a row finish.
local N = 300000

local function count(n, acc)
  if n == 0 then return acc end
  return count(n - 1, acc + 1)
end
print(count(N, 0))

local even, odd
function even(n) if n == 0 then return true end return odd(n - 1) end
function odd(n) if n == 0 then return false end return even(n - 1) end
print(even(N), odd(N))

function down(n) if n == 0 then return "ground" end return further(n) end
function further(n) return down(n - 1) end
print(down(N))

local obj = {steps = 0}
function obj:go(n)
  self.steps = self.steps + 1
  if n == 0 then return self.steps, "steps" end
  return self:go(n - 1)
end
print(obj:go(N))

-- Several results, extra arguments, and captures.
local function spread(n, ...)
  if n == 0 then return ... end
  return spread(n - 1, ...)
end
print(spread(N, 1, nil, "three", nil))
print((spread(N, "first", "second")))
print(#{spread(N, 1, 2, 3)}, select("#", spread(N)))
local function counter()
  local seen = 0
  local function step(n)
    seen = seen + 1
    if n == 0 then return seen end
    return step(n - 1)
  end
  return step
end
print(counter()(N) + 0.5)

-- Through a table of functions, a callable table and a closure passed on.
local states = {}
states.a = function(n) if n == 0 then return "a" end return states.b(n - 1) end
states.b = function(n) if n == 0 then return "b" end return states.a(n - 1) end
print(states.a(N), states.a(N + 1))
local callable = setmetatable({}, {__call = function(self, n)
  if n == 0 then return "called" end
  return self(n - 1)
end})
print(callable(N))
local function k(n, cont) if n == 0 then return cont("done") end return k(n - 1, cont) end
print(k(N, function(x) return x end))

-- What waits for the result: an operand, an argument, a loop, a store,
-- protected calls, metamethods, comparators, iterators, coroutines.
print(1 + count(N, 0), -count(N, 0), count(N, 0) .. "")
local t = {count(N, 0), v = count(N, 1)}
print(t[1], t.v)
for i = count(N, 0), count(N, 0) + 1 do io.write(i, " ") end print()
print(pcall(count, N, 0))
print(pcall(function() return count(N, 0) end))
local mt = setmetatable({}, {
  __index = function(_, n) return count(n, 0) end,
  __add = function(_, n) return count(n, 1) end,
  __len = function() return count(N, 2) end,
})
print(mt[N], mt + N, #mt)
local list = {3, 1, 2}
local function less(a, b, n) if n == 0 then return a < b end return less(a, b, n - 1) end
table.sort(list, function(a, b) return less(a, b, N // 10) end)
print(table.concat(list, " "))
print((("x"):gsub("x", function() return "<" .. count(N, 0) .. ">" end)))
print(coroutine.wrap(function() return count(N, 0) end)())
local co = coroutine.wrap(function(n)
  local function turn(n) if n == 0 then return "last" end
    if n % 100000 == 0 then coroutine.yield(n) end
    return turn(n - 1)
  end
  return turn(n)
end)
print(co(N), co(), co(), co())

-- Errors leave from where they are raised.
local function fail(n) if n == 0 then error("at the end") end return fail(n - 1) end
print(pcall(fail, N))
local function missing(n) if n == 0 then return nowhere(n) end return missing(n - 1) end
print(pcall(missing, N))
print(count(N, 0))
