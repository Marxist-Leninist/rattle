#!/usr/bin/env bash
set -euo pipefail
: "${HOST_CLOSURE:?checked host bundle}"
: "${RATTLE:?exact compiler binary}"
D="$(cd "$(dirname "$0")" && pwd)"; cd "$HOST_CLOSURE"; mapfile -t LOGIC < logic.args
printf '%s  %s\n' f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0 "$RATTLE" | sha256sum -c -
printf '%s  %s\n' 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985 logic.hashes 0b17c876bc7e2c66fc7b1ad633ba786dc7971837b3ad56b7ef5a2e7feedd4435 core.theorem c2ae040363a50bcfe61830343995755b37359bbc3318c4bbee7c9370b8f02f6d core.rti 64aa0cfaec99617ede0e9135485bc82310c0601301fe4a99db3433667d042a6d core.contracts | sha256sum -c -
ulimit -v 4194304
out="$(mktemp -d)"
run(){ timeout 60s nice -n19 "$RATTLE" "$@"; }
common=(--threads 1 --crate-name os --library-crates core,os --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
specs=(--antt "Lib.antt=$D/os-specs/Lib.antt" --antt "Linux.antt=$D/os-specs/Linux.antt" --antt "Io.antt=$D/os-specs/Io-spaced.antt")
run interface --crate-name os --library-crates core,os --interface core.rti --codegen-interface core.rtc --output "$out/os.rti" --codegen-output "$out/os.rtc" "$D/os-byte-spaced.rt"
run contracts "${common[@]}" --interface core.rti --contracts core.contracts "${specs[@]}" --output "$out/os.contracts" "$D/os-byte-spaced.rt"
sha256sum "$out/os.rti" "$out/os.rtc" "$out/os.contracts"
if [[ "${1:-}" == trial ]]; then
 rc=0; run theorem "${common[@]}" --interface core.rti --contracts core.contracts --contracts "$out/os.contracts" --antt "Lib.antt=$D/Lib.antt" --output "$out/os.theorem" "$D/os-byte-spaced.rt" >"$out/blocker.log" 2>&1 || rc=$?
 test "$rc" -eq 1
 for g in read_one-by_hand read_one-io-by_hand write_one-by_hand write_one-io-by_hand; do grep -F "$g" "$out/blocker.log"; done
 printf 'Known manual proof blocker reproduced; no theorem.\n'
fi
