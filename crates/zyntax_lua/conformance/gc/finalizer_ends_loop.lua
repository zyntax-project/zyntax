local finish = false; local u = setmetatable({}, {__gc = function () finish = true end})
repeat u = {} until finish print "1"
