#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# This deliberately tests a different, packed ABI in an isolated directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
r="${RATTLE_BIN:?set RATTLE_BIN}"
in=$(realpath "${1:?existing output of bridge/build.sh}")
new="${2:?new empty destination for the regression fixture}"
mkdir -- "$new"
new=$(realpath "$new")
for kind in baseline optimized; do
    mkdir "$new/$kind"
    (
        cd "$new/$kind"
        cp "$here/packed_input.rt" exports.rt
        cp "$in"/{bf16_bridge.rt,snapshot_range.rt,core.rti,core.rtc,core.rtg,core.rto} .
        a=(--library-crates core --crate-name exports --threads 1)
        b=(--interface core.rti --codegen-interface core.rtc)
        if [[ "$kind" == baseline ]]; then
            "$r" object --baseline "${a[@]}" "${b[@]}" --output exports.rto exports.rt
        else
            "$r" bodies "${a[@]}" "${b[@]}" --output exports.rtb exports.rt
            "$r" object -O3 "${a[@]}" --output exports.rto exports.rtb core.rtg
        fi
        "$r" imports --crate-name exports --output imports.o core.rto exports.rto
        "${CC:-cc}" -shared -Wl,-z,nodelete imports.o -pthread -o image.so
        "$r" link --unproved --crate-name exports --output libpacked.so --image image.so core.rto exports.rto
    )
done
python3 -B "$here/check.py" "$new"
