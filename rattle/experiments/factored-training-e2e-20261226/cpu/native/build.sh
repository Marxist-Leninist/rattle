#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
compiler="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
test "$(sha256sum "$compiler" | cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
sha256sum "$compiler" > TOOLCHAIN.sha256
# Primitive-only Rattle source has no core-library or Rust dependency.
timeout 45 "$compiler" bodies --threads 1 --crate-name scatter --output scatter.rtb scatter.rt
(ulimit -v 12582912; timeout 45 "$compiler" object -O3 --no-fallback --threads 1 --crate-name scatter --output scatter.rto scatter.rtb)
timeout 45 "$compiler" imports --crate-name scatter --output imports.o scatter.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
timeout 45 "$compiler" link --unproved --crate-name scatter --output librattle_scatter.so --image image.so scatter.rto
cc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -Wall -Wextra -Werror -shared -fPIC scatter.c -o libc_scatter.so
nm -D librattle_scatter.so | grep ' T embedding_scatter$'
nm -D libc_scatter.so | grep ' T embedding_scatter$'
sha256sum scatter.rt scatter.c build.sh verify.py > SOURCES.sha256
sha256sum librattle_scatter.so libc_scatter.so > BINARIES.sha256
