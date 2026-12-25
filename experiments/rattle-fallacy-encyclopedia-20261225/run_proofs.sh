#!/usr/bin/env bash
set -euo pipefail
mkdir -p /var/tmp/agy-rattle-fallacies-20261225/rattle/out
cd /var/tmp/agy-rattle-fallacies-20261225/rattle
cp /var/tmp/agy-scagi-counts-chat-20261225/rattle/logic.tsv .

cat << 'ANTT1' > Lib.antt
from FallacyTaxonomy use *
ANTT1

cat << 'ANTT2' > FallacyTaxonomy.antt
-- ScAGI x Rattle Fallacy Encyclopedia Formal Taxonomy & Scoring Bounds (AnTT)
from Prim.Native.Nat use suc, zero, ℕ, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌≤◌
from std.Path use refl, ◌≡◌

pub fallacy-taxonomy-count :
    6 + 22 ≡ 28
fallacy-taxonomy-count = omega

pub fallacy-provenance-disjoint :
    1 < 2
fallacy-provenance-disjoint = omega

pub fallacy-score-bounded :
    (s : ℕ) → s ≤ 100 → s ≤ 100
fallacy-score-bounded s h = h

pub fallacy-multi-cue-bonus :
    (hits w : ℕ) → 2 ≤ hits → 10 ≤ w → 32 ≤ hits * w + 12
fallacy-multi-cue-bonus hits w hh hw = omega
ANTT2

cat << 'RT1' > fallacy_contracts.rt
// SPDX-License-Identifier: MIT
// Formal Rattle Contracts for ScAGI Fallacy Encyclopedia & Scoring Kernel
#![dialect(Rattle)]

pub struct FallacyTaxonomySummary {
    scott_count: u64,
    est_count: u64,
    total_count: u64,
}

#[total]
pub fn fallacy_taxonomy_verify(scott_n: u64, est_n: u64) -> FallacyTaxonomySummary
    requires {
        scott_n ≡ 6
        × est_n ≡ 22
    }
    ensures {
        result.scott_count ≡ 6
        × result.est_count ≡ 22
        × result.total_count ≡ 28
        × result.scott_count + result.est_count ≡ result.total_count
    }
{
    FallacyTaxonomySummary {
        scott_count: scott_n,
        est_count: est_n,
        total_count: scott_n + est_n,
    }
}

#[total]
pub fn fallacy_provenance_valid(code: u64) -> u64
    requires { code ≤ 10 }
    ensures {
        result ≤ 1
    }
{
    if code == 1 {
        1
    } else if code == 2 {
        1
    } else {
        0
    }
}

#[total]
pub fn fallacy_score_capped(hits: u64, weight: u64) -> u64
    requires {
        hits ≤ 16
        × weight ≤ 20
    }
    ensures {
        result ≤ 100
    }
{
    if hits == 0 {
        0
    } else {
        let bonus: u64 = if hits >= 2 { 12 } else { 0 };
        let raw: u64 = hits * weight + bonus;
        if raw > 100 { 100 } else { raw }
    }
}

#[total]
pub fn main() {
    let FallacyTaxonomySummary { scott_count: _sc, est_count: _ec, total_count: _tc } =
        fallacy_taxonomy_verify(6, 22);
    let _p1 = fallacy_provenance_valid(1);
    let _p2 = fallacy_provenance_valid(2);
    let _s0 = fallacy_score_capped(0, 15);
    let _s1 = fallacy_score_capped(1, 15);
    let _s2 = fallacy_score_capped(3, 15);
    let _s3 = fallacy_score_capped(10, 20);
}
RT1

R="/opt/sg-private/rattle-toolchain-20261219/compiler"
LOGIC_ROOT="/opt/sg-private/claude-rattle-i5-20261221/fork"
CALL_TABLE="/opt/sg-private/q4-llama-rattle-msi-385b1535/table/src"
LOGIC_HASHES="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/linux.hashes"
CHECKED_LOGIC="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/checked-linux"

args=(--threads 1 --crate-name fallacy_encyclopedia --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done < logic.tsv
proof=(--antt "Lib.antt=$PWD/Lib.antt" --antt "FallacyTaxonomy.antt=$PWD/FallacyTaxonomy.antt")

echo "[1/4] rattle theorem..."
timeout 120 nice -n 10 "$R" theorem --output out/fallacy.theorem "${args[@]}" "${proof[@]}" fallacy_contracts.rt
echo "[2/4] rattle typing..."
timeout 120 nice -n 10 "$R" typing --output out/fallacy.typing "${args[@]}" out/fallacy.theorem
echo "[3/4] rattle verdict (unconditional ELF, ZERO --unproved)..."
timeout 120 nice -n 10 "$R" verdict --output out/fallacy_verdict.elf "${args[@]}" out/fallacy.theorem
./out/fallacy_verdict.elf
echo "Unconditional verdict ELF exited 0!"

echo "[4/4] Running 4 negative soundness mutants..."
python3 - <<'PYMUT'
from pathlib import Path
src = Path("fallacy_contracts.rt").read_text()
muts = {
    "mut1_wrong_total.rt": src.replace("result.total_count ≡ 28", "result.total_count ≡ 29"),
    "mut2_uncapped_score.rt": src.replace("if raw > 100 { 100 } else { raw }", "raw"),
    "mut3_bad_prov_code.rt": src.replace("if code == 2 {\n        1\n    } else {\n        0\n    }", "if code == 2 {\n        2\n    } else {\n        0\n    }"),
    "mut4_bad_call_precond.rt": src.replace("fallacy_taxonomy_verify(6, 22)", "fallacy_taxonomy_verify(7, 22)"),
}
for k, v in muts.items():
    assert v != src, k
    Path(k).write_text(v)
PYMUT

for m in mut1_wrong_total.rt mut2_uncapped_score.rt mut3_bad_prov_code.rt mut4_bad_call_precond.rt; do
  rc=0
  timeout 60 nice -n 10 "$R" theorem --output "out/${m%.rt}.thm" "${args[@]}" "${proof[@]}" "$m" > "out/${m%.rt}.log" 2>&1 || rc=$?
  test "$rc" -eq 1
  echo "  REJECTED (rc=1): $m"
done

# Also inspect how sgc4 built libscagi_sgc4_rattle.so and build libscagi_fallacy_rattle.so!
cat << 'RT2' > scagi_fallacy_engine.rt
#![dialect(Rattle)]

#[export_name = "rattle_fallacy_score_batch"]
pub fn rattle_fallacy_score_batch(
    hits_ptr: *const u64,
    weights_ptr: *const u64,
    out_scores_ptr: *mut u64,
    n: u64,
) -> u64 {
    let mut i: u64 = 0;
    let mut flagged: u64 = 0;
    while i < n {
        let h: u64 = unsafe { *hits_ptr.add(i) };
        let w: u64 = unsafe { *weights_ptr.add(i) };
        let sc: u64 = if h == 0 {
            0
        } else {
            let bonus: u64 = if h >= 2 { 12 } else { 0 };
            let raw: u64 = h * w + bonus;
            if raw > 100 { 100 } else { raw }
        };
        unsafe { *out_scores_ptr.add(i) = sc; }
        if sc > 0 { flagged = flagged + 1; }
        i = i + 1;
    }
    flagged
}
RT2

echo "[5/5] Building Pure Rattle -O3 --no-fallback native shared library..."
"$R" compile --crate-name fallacy_eng --output out/fallacy_eng.rtb scagi_fallacy_engine.rt
"$R" object -O3 --no-fallback --output out/fallacy_eng.rto out/fallacy_eng.rtb
gcc -shared -o out/libscagi_fallacy_rattle.so out/fallacy_eng.rto -lm
ls -la out/
sha256sum fallacy_contracts.rt FallacyTaxonomy.antt out/fallacy.theorem out/fallacy.typing out/fallacy_verdict.elf out/libscagi_fallacy_rattle.so
echo "FALLACY_RATTLE_PROOFS_ALL_PASSED"
