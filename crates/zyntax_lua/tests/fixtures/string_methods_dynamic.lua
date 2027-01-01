-- Methods found through the metatable strings share, on values whose
-- type only the run knows.
local words = { "abc", "a,b,c", "  x  " }
local function id(...) return ... end
local w = id(words[1])
print(w:upper(), w:len(), w:sub(2, 3), w:rep(2, "-"))
print(words[2]:find(",", 1, true), words[2]:gsub(",", ";"))
for part in id(words[2]):gmatch("[^,]+") do io.write(part, " ") end
print()
print(id("%d"):format(7), id("x"):byte())
-- From a coroutine, and inside a protected call.
print(coroutine.wrap(function() return id(words[3]):match("%S") end)())
print(pcall(function() return id("q"):nothing() end))
