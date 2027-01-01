#!/usr/bin/env bash
# Check how each language executable given is linked for Linux: LLVM's
# system libraries and the C++ runtime are linked in, its relative
# relocations are packed, those of LLVM's data and its static initialisers
# are left to the runtime, and zylua exports the Lua C API. The build falls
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
  sections=$(readelf -SW "$binary" | sed -E 's/^ *\[ *[0-9]+\] *//')
  # Name, type, address, offset and size of the section.
  size=$(awk '$1 == ".zyntax_llvm_init" {print $5}' <<<"$sections")
  echo "deferred initialisers: 0x${size:-0} bytes"
  [ $((16#${size:-0})) -gt 0 ] ||
    fail "$binary does not defer LLVM's static initialisers"
  # The runtime applies what the loader's size leaves out of the section.
  table=$(awk '$1 == ".relr.dyn" {print $5}' <<<"$sections")
  applied=$(awk '$2 == "(RELRSZ)" {print $3}' <<<"$dynamic")
  echo "packed relocations: 0x${table:-0} bytes, ${applied:-0} at launch"
  [ "${applied:-0}" -lt $((16#${table:-0})) ] ||
    fail "$binary relocates LLVM's data at launch"
  case "$(basename "$binary")" in
    zylua*)
      nm -D --defined-only "$binary" | grep -qw lua_pcallk ||
        fail "$binary does not export the Lua C API"
      ;;
  esac
done
exit "$failed"
