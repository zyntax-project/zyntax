-- One call, two long loops: the running frame leaves the first loop into
-- a region that holds both.
local function main()
  local a = 0
  for i = 1, 150000000 do a = a + i % 7 end
  local b = 0
  for i = 1, 150000000 do b = b + i % 11 end
  return a + b
end
-- Lets the compiles under way finish: the trace has to show what was
-- decided before the program calls again or exits.
local function settle()
  local start = os.time()
  while os.time() - start < 2 do end
end
print(main())
settle()
