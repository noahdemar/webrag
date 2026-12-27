#!/bin/sh
# src/pixels.c -> src/pixels-wasm.js. Needs a clang and wasm-ld that target wasm32
# (Emscripten's do: brew install emscripten).
set -e
cd "$(dirname "$0")/.."
BIN=${LLVM_BIN:-$(ls -d /opt/homebrew/Cellar/emscripten/*/libexec/llvm/bin | tail -1)}
T=$(mktemp -d)
"$BIN/clang" --target=wasm32 -O3 -msimd128 -ffreestanding -ffp-contract=off -fno-builtin-memset -fvisibility=hidden -c src/pixels.c -o "$T/p.o" -isystem "$("$BIN/clang" -print-resource-dir)/include"
"$BIN/wasm-ld" --no-entry --export-dynamic --export=__heap_base --strip-all "$T/p.o" -o "$T/p.wasm"
{ echo "// Built from pixels.c by tools/build_pixels.sh. Do not edit."; printf 'export default "%s";\n' "$(base64 < "$T/p.wasm" | tr -d '\n')"; } > src/pixels-wasm.js
wc -c "$T/p.wasm"; rm -r "$T"
