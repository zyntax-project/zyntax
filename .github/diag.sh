#!/bin/bash
R=$(cd $1 && pwd); D=$(mktemp -d); cd $D
S=$GITHUB_WORKSPACE/crates/zyntax_lua/conformance/gc/finalizers_end_loops.lua
lscpu | grep "Model name"
cat > s1.lua <<'L'
local function GC1 ()
  local u
  local b
  local finish = false
  u = setmetatable({}, {__gc = function () finish = true end})
  b = {34}
  repeat u = {} until finish
  assert(b[1] == 34)
  print "1"
end
GC1()
L
cat > s2.lua <<'L'
local function GC1 ()
  local u
  local finish = false; local i = 1
  u = setmetatable({}, {__gc = function () finish = true end})
  repeat i = i + 1; u = tostring(i) .. tostring(i) until finish
  print "2"
end
GC1()
L
cat > s3.lua <<'L'
local function GC1 ()
  local u
  local finish = false
  u = setmetatable({}, {__gc = function () finish = true end})
  repeat local i; u = function () return i end until finish
  print "3"
end
GC1()
L
cp $S whole.lua
for s in s1 s2 s3 whole; do
  $R/zylua build $s.lua -o $s || continue
  for i in 1 2 3; do
  echo "== $s run"; timeout 10 $R/zylua run $s.lua; echo "status $?"
  echo "== $s built"; timeout 10 ./$s; echo "status $?"
  done
  for v in ZYNTAX_DISABLE_PORTABLE_CODE=1 ZYNTAX_DISABLE_OSR=1 ZYNTAX_DISABLE_WARM_UP=1 ZYNTAX_BASELINE_THRESHOLD=100000000; do
    echo "== $s $v"; env $v timeout 10 ./$s; echo "status $?"
  done
  echo "== trace"; ZYNTAX_TRACE_GC=1 ZYNTAX_OSR_TRACE=1 ZYNTAX_TRACE_TIER_UP=1 ZYNTAX_TRACE_INSTALLS=1 ZYNTAX_TRACE_PORTABLE=1 timeout 5 ./$s 2>&1 | head -60 | cut -c1-220
done
for p in bench_nbody bench_mandelbrot; do
  f=$GITHUB_WORKSPACE/crates/zynml/benchmarks/$p.zynml
  $R/zynml build $f -o $p
  for i in 1 2; do for w in "$R/zynml run $f" "$R/zynml run --profile tiered-prod $f" "./$p" "env ZYNTAX_DISABLE_PORTABLE_CODE=1 ./$p"; do
    a=$(date +%s%N); $w > /dev/null 2>&1; echo "$p $(( ($(date +%s%N)-a)/1000000 )) ms: $w"; done; done
done
