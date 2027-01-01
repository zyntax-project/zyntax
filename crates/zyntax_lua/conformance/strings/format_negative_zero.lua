-- C keeps the sign of a negative zero.
local z = -0.0
print(string.format("%g|%.3f|%5.1f|%e|%+g|% g", z, z, z, z, z, z))
print(string.format("%E|%G|%#g|%05.1f|%-6g|%a", z, z, z, z, z, z))
print(string.format("%.0f|%.1f|%g|%+g|% g", -0.4, -0.04, 0.0, 0.0, 0.0))
print(("%.2f"):format(-1 * 0.0))
