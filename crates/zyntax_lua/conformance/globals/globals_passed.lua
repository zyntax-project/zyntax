local function patch(env)
  env.string.upper = function() return "patched" end
  env.tostring = function() return "a string" end
end
patch(_G)
print(string.upper("a"), ("a"):upper(), tostring(1))
