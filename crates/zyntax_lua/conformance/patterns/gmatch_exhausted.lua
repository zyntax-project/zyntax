-- An exhausted `gmatch` iterator returns no value.
local it = ("abc"):gmatch("%d")
print(select("#", it()), select("#", it()))
local one = string.gmatch("a1", "%d")
print(one(), select("#", one()), (one()))
for word in string.gmatch("one two", "%a+") do io.write(word, ".") end print()
local words = string.gmatch("one two", "%a+")
for word in words do io.write(word, ".") end print(select("#", words()))
