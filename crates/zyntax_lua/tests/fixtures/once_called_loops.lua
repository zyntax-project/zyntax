-- One call, two long loops: the running frame leaves the first loop into
-- a region that holds both.
local function main()
  local a = 0
  for i = 1, 30000000 do a = a + i % 7 end
  local b = 0
  for i = 1, 30000000 do b = b + i % 11 end
  return a + b
end
print(main())
