#!/bin/bash
# prove.sh <release dir>
set -u
R=$1; P=.github/prove.py; J=4; bad=0
lua=$(find crates/zyntax_lua/conformance -name '*.lua' -not -path '*/official*' -not -path '*/capi/*' -not -path '*/modules/lib/*' | sort)
luab=$(ls crates/zyntax_lua/benchmarks/*.lua)
py=$(find crates/zyntax_python/conformance -name '*.py' -not -path '*/modules/lib/*' | sort)
pyb=$(ls crates/zyntax_python/benchmarks/*.py | grep -v run.py)
ml=$(ls crates/zynml/examples/*.zynml crates/zynml/benchmarks/*.zynml | grep -v bench_llm)
python3 $P same zylua $R/zylua $J $lua $luab || bad=1
python3 $P same zypy $R/zypy $J $py $pyb || bad=1
python3 $P same zynml $R/zynml $J $ml || bad=1
mkdir -p t; echo 'print("hello")' | tee t/hello.lua > t/hello.py; : > t/empty.lua; : > t/empty.py
for l in lua:zylua py:zypy; do e=${l%%:*}; b=${l##*:}
  $R/$b build t/hello.$e -o t/hello-$b; for i in 1 2 3; do t/hello-$b > /dev/null; $R/$b run t/hello.$e >/dev/null; done
  echo "== $b built"; ZYNTAX_TRACE_LOWER_PHASES=1 ZYNTAX_TRACE_PORTABLE=1 t/hello-$b 2>&1 | grep -v "relocs" | cut -c1-250
  echo "== $b run"; ZYNTAX_TRACE_LOWER_PHASES=1 ZYNTAX_TRACE_PORTABLE=1 $R/$b run t/hello.$e 2>&1 | grep -v "relocs" | cut -c1-250
done
python3 $P time zylua $R/zylua 41 t/empty.lua t/hello.lua $(ls crates/zyntax_lua/benchmarks/*.lua)
python3 $P time zypy $R/zypy 21 t/empty.py t/hello.py $pyb
python3 $P time zynml $R/zynml 11 crates/zynml/examples/test_01_println_string.zynml crates/zynml/examples/hello.zynml crates/zynml/benchmarks/bench_{fib,nbody,method_call,mandelbrot,collatz}.zynml
exit $bad
