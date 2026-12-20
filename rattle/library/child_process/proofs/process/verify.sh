#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
src=${1:-"$here/../../linux.c"}
tmp=$(mktemp -d)
tmp=$(cd -- "$tmp" && pwd)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$src" "$tmp/linux.c"
cp -- "$here/process.c" "$tmp/"
cd "$tmp"
sha256sum linux.c
cbmc --version

# The second spawn entry uses the exact post-argv part from the same file.
extract_suffix() {
    python3 - <<'PY'
from pathlib import Path
src = Path("linux.c").read_text()
anchor = '    char *envp[] = { NULL };'
if src.count(anchor) != 1:
    raise SystemExit("Missing or ambiguous argv boundary")
start = src.index(anchor)
end = src.index('\n}', start) + 2
if not src.index('int32_t rt_child_spawn(') < start < end < src.index('int32_t rt_child_wait('):
    raise SystemExit("Review the spawn boundary")
Path('suffix.inc').write_text(
    'static int32_t spawn_suffix(char **argv, int32_t *pidfd) {\n'
    f'#line {src.count(chr(10),0,start)+1} "linux.c"\n' + src[start:end] + '\n')
PY
}

extract_suffix
common=(process.c --no-malloc-may-fail --drop-unused-functions --slice-formula)
checks=(--unwinding-assertions --bounds-check --pointer-check --signed-overflow-check
        --unsigned-overflow-check --pointer-overflow-check --memory-cleanup-check
        --memory-leak-check)
for entry in verify_wait verify_stop verify_release verify_spawn verify_suffix; do
    bound=4
    if [[ $entry == verify_spawn ]]; then bound=9; fi
    args=("${common[@]}" --function "$entry" --unwind "$bound")
    echo "$entry"
    cbmc "${args[@]}" "${checks[@]}" > proof.log 2>&1 || {
        cat proof.log
        exit 1
    }
    grep -E 'of [0-9]+ failed|VERIFICATION SUCCESSFUL' proof.log
    # Coverage uses a separate existential search. CBMC disables unwinding
    # assertions for --cover. Only the preceding pass establishes safety.
    cbmc "${args[@]}" -DCOVERAGE --cover cover > reach.log 2>&1 || { cat reach.log; exit 1; }
    grep 'covered' reach.log
    if ! grep -Eq '^\*\* [1-9][0-9]* of [1-9][0-9]* covered \(100[.]0%\)' reach.log; then
        cat reach.log
        exit 1
    fi
done

# Negative controls operate only on scratch copies. Fail on tool errors or
# unrelated findings as well as on any mutation that goes undetected.
cp linux.c clean.c
expect_failure() {
    local entry=$1 edit=$2 assertion=$3 status=0
    sed "$edit" clean.c > linux.c
    extract_suffix
    cbmc "${common[@]}" "${checks[@]}" --function "$entry" --unwind 4 > control.log 2>&1 || status=$?
    if [[ $status != 10 ]] || ! grep -Fq "$assertion: FAILURE" control.log; then
        cat control.log
        exit 1
    fi
    printf 'Detected mutation in %s (%s)\n' "$entry" "$assertion"
}
expect_failure verify_wait 's/1 + WEXITSTATUS/2 + WEXITSTATUS/' 'result == (int)exit_code + 1'
expect_failure verify_stop 's/force ? SIGKILL : SIGTERM/force ? SIGTERM : SIGKILL/' \
    'sig == (force_arg != 0 ? SIGKILL : SIGTERM)'
expect_failure verify_release 's/if (fd >= 0)/if (fd > 0)/' 'closes == (fd_arg >= 0 ? 1 : 0)'
expect_failure verify_suffix '/posix_spawnattr_destroy(&attr)/d' \
    'actions_live && actions_live == a && !attr_live && owned'
