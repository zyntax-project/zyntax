local one = { "abc" }
local key = "up" .. "per"
print(load("return ('abc'):upper()")())
load("string.zz = function(s) return s .. '?' end")()
print(one[1]:zz())
print(one[1][key](one[1]))
print(load("local t = ... return t[1].len")(one)(one[1]))
