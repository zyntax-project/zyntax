#!/usr/bin/env bash
# Check what macOS does when it launches each executable given: it loads
# system libraries only, and runs no static initialiser of the executable.
# Every argument is one executable, run as `<executable> --version`; its
# exit status does not matter.
set -u
failed=0
for binary in "$@"; do
  foreign=$(otool -L "$binary" | tail -n +2 | awk '{print $1}' |
    grep -v -e '^/usr/lib/' -e '^/System/Library/')
  if [ -n "$foreign" ]; then
    echo "::error::$binary loads libraries from outside the system: $foreign"
    failed=1
  fi
  trace=$(DYLD_PRINT_INITIALIZERS=1 "$binary" --version 2>&1)
  if ! grep -q 'running initializer' <<<"$trace"; then
    echo "::error::$binary printed no initialiser trace, so nothing was checked"
    failed=1
  fi
  own=$(grep 'running initializer' <<<"$trace" | grep -c "/$(basename "$binary")\$")
  if [ "$own" -ne 0 ]; then
    echo "::error::$binary runs $own static initialisers at launch"
    failed=1
  fi
done
exit "$failed"
