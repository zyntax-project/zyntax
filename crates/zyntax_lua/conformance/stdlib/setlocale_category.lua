-- `os.setlocale` takes the categories C has.
print(os.setlocale(nil, "all"), os.setlocale("C", "numeric"), os.setlocale("C", "time"))
print(pcall(function() return os.setlocale(nil, "bogus") end))
print(pcall(function() return os.setlocale("C", "") end))
