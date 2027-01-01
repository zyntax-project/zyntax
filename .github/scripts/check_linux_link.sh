#!/usr/bin/env bash
# Check how each language executable given is linked for Linux: LLVM's
# system libraries and the C++ runtime are linked in, its relative
# relocations are packed, LLVM's static initialisers sit in the section the
# runtime runs them from, and zylua exports the Lua C API. The build falls
# back quietly when an archive or linker support is missing, and every
# other test passes then.
set -u
failed=0
fail() {
  echo "::error::$1"
  failed=1
}
for binary in "$@"; do
  dynamic=$(readelf -dW "$binary") || exit 1
  echo "$binary"
  grep -E 'NEEDED|RELR' <<<"$dynamic"
  if grep -qE 'NEEDED.*\[lib(ffi|z|zstd|stdc\+\+)\.so' <<<"$dynamic"; then
    fail "$binary loads at launch a library that the build links in"
  fi
  grep -q '(RELR)' <<<"$dynamic" ||
    fail "$binary does not pack its relative relocations"
  # Name, type, address, offset and size of the section.
  deferred=$(readelf -SW "$binary" | grep -F ' .zyntax_llvm_init ')
  size=$(sed -E 's/^ *\[ *[0-9]+\] *//' <<<"$deferred" | awk '{print $5}')
  echo "deferred initialisers: 0x${size:-0} bytes"
  [ $((16#${size:-0})) -gt 0 ] ||
    fail "$binary does not defer LLVM's static initialisers"
  case "$(basename "$binary")" in
    zylua*)
      nm -D --defined-only "$binary" | grep -qw lua_pcallk ||
        fail "$binary does not export the Lua C API"
      ;;
  esac
done
exit "$failed"
