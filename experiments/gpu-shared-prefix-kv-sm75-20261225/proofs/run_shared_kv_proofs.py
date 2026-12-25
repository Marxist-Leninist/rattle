"""Build and verify formal AnTT/Rattle proofs + UNCONDITIONAL native verdict ELF (ZERO --unproved!)
+ 8 adversarial negative soundness mutants for Rattle-CUDA Shared-Prefix Multi-Agent KV Reuse (sm_75).
"""
import hashlib
import json
import pathlib
import subprocess
import time

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(pathlib.Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE_DIR = pathlib.Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
CORE_RTI = str(CORE_DIR / "core.rti")
CORE_CTR = str(CORE_DIR / "core.contracts")
CORE_THM = str(CORE_DIR / "core.theorem")

BASE = pathlib.Path("/var/tmp/agy-rattle-shared-kv-sm75-20261225/proof")
BASE.mkdir(parents=True, exist_ok=True)

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

ANTT_BOUNDS = """-- Formal Proofs for Rattle-CUDA Shared-Prefix Multi-Agent KV Reuse (sm_75)
-- Anchored to RattleIeee.Float.binary32 and RattleIeee.Bits.

from Prim.Native.Nat use suc, zero, ℕ, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌≤◌, ◌^◌
from RattleIeee.Float use binary32, emax, prec
from RattleIeee.Bits use hid, ones
from native.Nat use mul-le-mul_left, mul-le-mul_right
from std.Path use refl, ◌≡◌

pub ieee-binary32-prec-eq : prec binary32 ≡ 24
ieee-binary32-prec-eq = refl

pub ieee-binary32-emax-eq : emax binary32 ≡ 127
ieee-binary32-emax-eq = refl

pub ieee-binary32-ones-eq : ones binary32 ≡ 255
ieee-binary32-ones-eq = refl

pub ieee-binary32-hid-eq : hid binary32 ≡ 8388608
ieee-binary32-hid-eq = refl

-- 1. Higham binary32 dot-product rounding bound gamma_n <= 2*n*u for all n <= 2^23
pub fp32-higham-gamma-le-2nu :
    (n : ℕ) → n ≤ hid binary32 → n * 16777216 ≤ (2 * n) * (16777216 - n)
fp32-higham-gamma-le-2nu n hn =
    let h2 : 16777216 ≤ 2 * (16777216 - n) = omega hn in
    let hmul : n * 16777216 ≤ n * (2 * (16777216 - n)) = mul-le-mul_left n h2 in
    omega (hn, hmul)

-- 2. Q*K^T inner-product error envelope for head_dim <= 128 (gamma_128 <= 256*u)
pub attn-qk-higham-bound :
    (hd s : ℕ) → hd ≤ 128 → (2 * hd) * s ≤ 256 * s
attn-qk-higham-bound hd s hhd =
    let h2 : 2 * hd ≤ 256 = omega hhd in
    mul-le-mul_right s h2

-- 3. Strict Cross-Agent Private Tail KV Memory Isolation:
--    For any distinct agents a1 < a2 and intra-agent offsets off1 < S, off2 < S,
--    agent a1's address is strictly less than agent a2's address (zero aliasing).
pub tail-kv-agent-disjoint :
    (a1 a2 off1 off2 s : ℕ) → a1 < a2 → off1 < s → off2 < s →
    a1 * s + off1 < a2 * s + off2
tail-kv-agent-disjoint a1 a2 off1 off2 s ha ho1 ho2 =
    let hstep : a1 + 1 ≤ a2 = omega ha in
    let hmul : (a1 + 1) * s ≤ a2 * s = mul-le-mul_right s hstep in
    omega (hmul, ho1, ho2)

-- 4. Agent Private Tail Upper Bound:
--    If a < B and off < S, then a * S + off < B * S.
pub tail-kv-within-total :
    (a b off s : ℕ) → a < b → off < s → a * s + off < b * s
tail-kv-within-total a b off s hab hoff =
    let hstep : a + 1 ≤ b = omega hab in
    let hmul : (a + 1) * s ≤ b * s = mul-le-mul_right s hstep in
    omega (hmul, hoff)

-- 5. Shared-Prefix vs Private-Tail Disjointness (Read-Only Prefix Immutability):
--    Prefix occupies [0 .. p_bytes); private tails start at tail_base >= p_bytes.
pub prefix-tail-disjoint :
    (p_off p_bytes tail_base t_off : ℕ) → p_off < p_bytes → p_bytes ≤ tail_base →
    p_off < tail_base + t_off
prefix-tail-disjoint p_off p_bytes tail_base t_off hp hbase = omega (hp, hbase)

-- 6. Exact B-Fold Shared-Prefix KV Read Bandwidth Reduction Identity:
--    kv_bytes + (B - 1) * kv_bytes = B * kv_bytes, and for B >= 2, kv_bytes >= 1: kv_bytes < B * kv_bytes.
pub shared-kv-bw-conservation :
    (b kv : ℕ) → 1 ≤ b → kv + (b - 1) * kv ≡ b * kv
shared-kv-bw-conservation b kv hb = grind hb

pub shared-kv-strict-bw-win :
    (b kv : ℕ) → 2 ≤ b → 1 ≤ kv → kv < b * kv
shared-kv-strict-bw-win b kv hb hkv =
    let hmul : 2 * kv ≤ b * kv = mul-le-mul_right kv hb in
    omega (hmul, hkv)

-- 7. Online Split-K Softmax Merge Denominator Strict Positivity:
--    When rescaled partition weights sum with at least one max-achieving partition (>= 1),
--    total denominator z_merged > 0 (zero division / NaN impossible).
pub splitk-merge-denom-pos :
    (z_pref z_tail w_pref w_tail : ℕ) →
    1 ≤ w_pref * z_pref + w_tail * z_tail →
    0 < w_pref * z_pref + w_tail * z_tail
splitk-merge-denom-pos z_pref z_tail w_pref w_tail h = omega h

-- 8. Convex Value Envelope: for softmax weight p >= 0 and |v| <= M, p * v <= p * M
pub attn-convex-value-envelope :
    (p v m : ℕ) → v ≤ m → p * v ≤ p * m
attn-convex-value-envelope p v m hvm = mul-le-mul_left p hvm

-- 9. Split-K Chunk Ceiling Coverage:
--    If prefix_len <= n_chunks * chunk_sz, every token t < prefix_len lies inside some chunk.
pub splitk-chunk-covers-prefix :
    (t prefix_len n_chunks chunk_sz : ℕ) →
    t < prefix_len → prefix_len ≤ n_chunks * chunk_sz →
    t < n_chunks * chunk_sz
splitk-chunk-covers-prefix t prefix_len n_chunks chunk_sz ht hcov = omega (ht, hcov)

-- 10. Multi-Layer Shared-Prefix VRAM Conservation:
--     L * kv + (B - 1) * (L * kv) = B * (L * kv)
pub shared-kv-vram-savings :
    (b l kv : ℕ) → 1 ≤ b → l * kv + (b - 1) * (l * kv) ≡ b * (l * kv)
shared-kv-vram-savings b l kv hb = grind hb

-- 11. Product Monotonicity Helper (for tile & shared-memory bounds):
pub nat-mul-le-both :
    (a b c d : ℕ) → a ≤ b → c ≤ d → a * c ≤ b * d
nat-mul-le-both a b c d hab hcd =
    let h1 : a * c ≤ b * c = mul-le-mul_right c hab in
    let h2 : b * c ≤ b * d = mul-le-mul_left b hcd in
    omega (h1, h2)
"""

RT_SOURCE = """#![dialect(Rattle)]
// Formal Rattle Contracts for Rattle-CUDA Shared-Prefix Multi-Agent KV Reuse (sm_75).

pub struct IsolationWitness {
    addr1: u64,
    addr2: u64,
    total_elems: u64,
}

// 1. Strict Cross-Agent Private Tail KV Isolation (zero cross-agent aliasing)
#[total]
pub fn tail_slot_isolation_guard(
    a1: u64, a2: u64, off1: u64, off2: u64, agent_stride: u64, n_agents: u64
) -> IsolationWitness
    requires {
        1 ≤ n_agents × n_agents ≤ 64
        × a1 < a2 × a2 < n_agents
        × 1 ≤ agent_stride × agent_stride ≤ 16777216
        × off1 < agent_stride × off2 < agent_stride
    }
    ensures {
        result.addr1 ≡ a1 * agent_stride + off1
        × result.addr2 ≡ a2 * agent_stride + off2
        × result.total_elems ≡ n_agents * agent_stride
        × result.addr1 < result.addr2
        × result.addr2 < result.total_elems
    }
{
    IsolationWitness {
        addr1: a1 * agent_stride + off1,
        addr2: a2 * agent_stride + off2,
        total_elems: n_agents * agent_stride,
    }
}

pub struct DisjointRegionWitness {
    prefix_addr: u64,
    tail_addr: u64,
}

// 2. Shared-Prefix Read-Only Non-Aliasing with Private Tail KV Buffers
#[total]
pub fn prefix_tail_non_overlap_guard(
    p_off: u64, p_bytes: u64, tail_base: u64, t_off: u64
) -> DisjointRegionWitness
    requires {
        p_off < p_bytes
        × p_bytes ≤ tail_base
        × tail_base ≤ 10000000000
        × t_off ≤ 10000000000
    }
    ensures {
        result.prefix_addr ≡ p_off
        × result.tail_addr ≡ tail_base + t_off
        × result.prefix_addr < result.tail_addr
    }
{
    DisjointRegionWitness {
        prefix_addr: p_off,
        tail_addr: tail_base + t_off,
    }
}

pub struct BandwidthWitness {
    shared_bytes: u64,
    naive_bytes: u64,
    saved_bytes: u64,
}

// 3. Exact B-Fold Prefix KV Read Bandwidth & VRAM Reduction Contract
#[total]
pub fn prefix_kv_bandwidth_guard(n_agents: u64, kv_bytes: u64) -> BandwidthWitness
    requires { 2 ≤ n_agents × n_agents ≤ 64 × 1 ≤ kv_bytes × kv_bytes ≤ 1000000000 }
    ensures {
        result.shared_bytes ≡ kv_bytes
        × result.naive_bytes ≡ n_agents * kv_bytes
        × result.saved_bytes ≡ (n_agents - 1) * kv_bytes
        × result.shared_bytes + result.saved_bytes ≡ result.naive_bytes
        × result.shared_bytes < result.naive_bytes
    }
{
    BandwidthWitness {
        shared_bytes: kv_bytes,
        naive_bytes: n_agents * kv_bytes,
        saved_bytes: (n_agents - 1) * kv_bytes,
    }
}

pub struct SplitKChunkWitness {
    n_chunks: u64,
    covered_tokens: u64,
}

// 4. Split-K Prefix Partitioning Coverage Contract (ceiling division, zero dropped tokens)
#[total]
pub fn splitk_chunk_cover_guard(prefix_len: u64, chunk_sz: u64) -> SplitKChunkWitness
    requires { 1 ≤ prefix_len × prefix_len ≤ 65536 × 1 ≤ chunk_sz × chunk_sz ≤ 2048 }
    ensures {
        result.n_chunks ≡ (prefix_len + chunk_sz - 1) / chunk_sz
        × result.covered_tokens ≡ result.n_chunks * chunk_sz
        × prefix_len ≤ result.covered_tokens
        × 1 ≤ result.n_chunks
    }
{
    let n_chunks = (prefix_len + chunk_sz - 1) / chunk_sz;
    SplitKChunkWitness {
        n_chunks,
        covered_tokens: n_chunks * chunk_sz,
    }
}

pub struct SplitKMergeWitness {
    z_total: u64,
    non_empty_ok: bool,
}

// 5. Online Split-K Softmax Merge Denominator Strict Positivity Contract
#[total]
pub fn splitk_softmax_merge_guard(
    z_pref_u: u64, z_tail_u: u64, w_pref_u: u64, w_tail_u: u64
) -> SplitKMergeWitness
    requires {
        z_pref_u ≤ 10000000 × z_tail_u ≤ 10000000
        × w_pref_u ≤ 1000 × w_tail_u ≤ 1000
        × 1 ≤ w_pref_u * z_pref_u + w_tail_u * z_tail_u
    }
    ensures {
        result.z_total ≡ w_pref_u * z_pref_u + w_tail_u * z_tail_u
        × 0 < result.z_total
        × result.non_empty_ok ≡ true
    }
{
    let z_total = w_pref_u * z_pref_u + w_tail_u * z_tail_u;
    SplitKMergeWitness {
        z_total,
        non_empty_ok: z_total > 0,
    }
}

pub struct KvAppendWitness {
    flat_idx: u64,
    agent_base: u64,
    agent_end: u64,
}

// 6. Private Tail KV Append Bounds Contract (strictly inside agent's private slice)
#[total]
pub fn kv_append_bounds_guard(
    agent_a: u64, n_agents: u64,
    kv_h: u64, n_kv: u64,
    pos_tail: u64, tail_cap: u64,
    d: u64, hd: u64
) -> KvAppendWitness
    requires {
        1 ≤ n_agents × n_agents ≤ 64 × agent_a < n_agents
        × 1 ≤ n_kv × n_kv ≤ 32 × kv_h < n_kv
        × 1 ≤ tail_cap × tail_cap ≤ 4096 × pos_tail < tail_cap
        × 1 ≤ hd × hd ≤ 128 × d < hd
    }
    ensures {
        result.agent_base ≡ agent_a * (n_kv * (tail_cap * hd))
        × result.agent_end ≡ (agent_a + 1) * (n_kv * (tail_cap * hd))
        × result.agent_base ≤ result.flat_idx
        × result.flat_idx < result.agent_end
    }
{
    let head_stride = tail_cap * hd;
    let agent_stride = n_kv * head_stride;
    let intra = kv_h * head_stride + pos_tail * hd + d;
    let agent_base = agent_a * agent_stride;
    KvAppendWitness {
        flat_idx: agent_base + intra,
        agent_base,
        agent_end: (agent_a + 1) * agent_stride,
    }
}

pub struct Sm75TileWitness {
    q_rows_per_cta: u64,
    smem_bytes: u64,
    err_num: u64,
    max_num: u64,
}

// 7. sm_75 Joint-Agent Tile Lowering, Shared Memory (<= 48 KiB), & Higham FP32 Dot Bound
#[total]
pub fn sm75_joint_tile_guard(
    b_tile: u64, r_gqa: u64, tk: u64, hd: u64, abs_sum_u: u64
) -> Sm75TileWitness
    requires {
        1 ≤ b_tile × b_tile ≤ 16
        × 1 ≤ r_gqa × r_gqa ≤ 4
        × 1 ≤ tk × tk ≤ 32
        × 1 ≤ hd × hd ≤ 128
        × abs_sum_u ≤ 1000000000
    }
    ensures {
        result.q_rows_per_cta ≡ b_tile * r_gqa
        × result.q_rows_per_cta ≤ 64
        × result.smem_bytes ≡ 2 * tk * hd * 2
        × result.smem_bytes ≤ 49152
        × result.err_num ≡ (2 * hd) * abs_sum_u
        × result.max_num ≡ 256 * abs_sum_u
        × result.err_num ≤ result.max_num
        × hd * 16777216 ≤ (2 * hd) * (16777216 - hd)
    }
{
    Sm75TileWitness {
        q_rows_per_cta: b_tile * r_gqa,
        smem_bytes: 2 * tk * hd * 2,
        err_num: (2 * hd) * abs_sum_u,
        max_num: 256 * abs_sum_u,
    }
}

pub struct Q4BlockWitness {
    n_blocks: u64,
    row_bytes: u64,
    block_byte_end: u64,
}

// 8. Q4_0 Group-32 Batched Decode Weight Addressing Guard (18 bytes/block = 2B fp16 + 16B nibbles)
#[total]
pub fn q4_0_decode_block_guard(k_blocks: u64, blk_idx: u64) -> Q4BlockWitness
    requires { 1 ≤ k_blocks × k_blocks ≤ 1024 × blk_idx < k_blocks }
    ensures {
        result.n_blocks ≡ k_blocks
        × result.row_bytes ≡ k_blocks * 18
        × result.block_byte_end ≡ (blk_idx + 1) * 18
        × result.block_byte_end ≤ result.row_bytes
    }
{
    Q4BlockWitness {
        n_blocks: k_blocks,
        row_bytes: k_blocks * 18,
        block_byte_end: (blk_idx + 1) * 18,
    }
}

#[total]
pub fn main() -> u8 {
    let IsolationWitness { addr1, addr2, total_elems } = tail_slot_isolation_guard(0, 15, 4095, 0, 65536, 16);
    let DisjointRegionWitness { prefix_addr, tail_addr } = prefix_tail_non_overlap_guard(3071, 3072, 3072, 0);
    let BandwidthWitness { shared_bytes, naive_bytes, saved_bytes } = prefix_kv_bandwidth_guard(16, 12582912);
    let SplitKChunkWitness { n_chunks, covered_tokens } = splitk_chunk_cover_guard(3072, 256);
    let SplitKMergeWitness { z_total, non_empty_ok } = splitk_softmax_merge_guard(1000, 250, 1000, 500);
    let KvAppendWitness { flat_idx, agent_base, agent_end } = kv_append_bounds_guard(7, 16, 3, 8, 63, 64, 127, 128);
    let Sm75TileWitness { q_rows_per_cta, smem_bytes, err_num, max_num } = sm75_joint_tile_guard(16, 4, 16, 128, 1000);
    let Q4BlockWitness { n_blocks, row_bytes, block_byte_end } = q4_0_decode_block_guard(96, 95);
    if addr1 < addr2 && addr2 < total_elems
        && prefix_addr < tail_addr
        && shared_bytes < naive_bytes && saved_bytes > 0
        && n_chunks >= 1 && covered_tokens >= 3072
        && z_total > 0 && non_empty_ok
        && agent_base <= flat_idx && flat_idx < agent_end
        && q_rows_per_cta <= 64 && smem_bytes <= 49152 && err_num <= max_num
        && n_blocks == 96 && block_byte_end <= row_bytes
    {
        0
    } else {
        1
    }
}
"""

LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
from Prim.Native.Nat use ◌*◌, ◌+◌
pub mod SharedPrefixKvBounds
mod proofs ⦃this_target : ThisTarget⦄ where
pub from native.List use lengths as default_tactic
from Rattle.shared_prefix_kv.crate.needs use
    tail_slot_isolation_guard-returns-goal,
    prefix_kv_bandwidth_guard-returns-goal,
    splitk_chunk_cover_guard-returns-goal,
    kv_append_bounds_guard-returns-goal,
    sm75_joint_tile_guard-returns-goal,
    q4_0_decode_block_guard-returns-goal
from SharedPrefixKvBounds use
    fp32-higham-gamma-le-2nu,
    attn-qk-higham-bound,
    tail-kv-agent-disjoint,
    tail-kv-within-total,
    shared-kv-strict-bw-win,
    nat-mul-le-both

pub tail_slot_isolation_guard-returns {𝓁} : tail_slot_isolation_guard-returns-goal {𝓁}
tail_slot_isolation_guard-returns known =
    let h1 = tail-kv-agent-disjoint known.args.a1 known.args.a2 known.args.off1 known.args.off2 known.args.agent_stride (omega known.requires) (omega known.requires) (omega known.requires) in
    let h2 = tail-kv-within-total known.args.a2 known.args.n_agents known.args.off2 known.args.agent_stride (omega known.requires) (omega known.requires) in
    grind_qf (h1, h2)

pub prefix_kv_bandwidth_guard-returns {𝓁} : prefix_kv_bandwidth_guard-returns-goal {𝓁}
prefix_kv_bandwidth_guard-returns known =
    let h = shared-kv-strict-bw-win known.args.n_agents known.args.kv_bytes (omega known.requires) (omega known.requires) in
    grind h

pub splitk_chunk_cover_guard-returns {𝓁} : splitk_chunk_cover_guard-returns-goal {𝓁}
splitk_chunk_cover_guard-returns known = grind

pub kv_append_bounds_guard-returns {𝓁} : kv_append_bounds_guard-returns-goal {𝓁}
kv_append_bounds_guard-returns known =
    let hs = known.args.tail_cap * known.args.hd in
    let h1 = tail-kv-within-total known.args.pos_tail known.args.tail_cap known.args.d known.args.hd (omega known.requires) (omega known.requires) in
    let h2 = tail-kv-within-total known.args.kv_h known.args.n_kv (known.args.pos_tail * known.args.hd + known.args.d) hs (omega known.requires) h1 in
    grind_qf (h1, h2)

pub sm75_joint_tile_guard-returns {𝓁} : sm75_joint_tile_guard-returns-goal {𝓁}
sm75_joint_tile_guard-returns known =
    let h1 = fp32-higham-gamma-le-2nu known.args.hd (omega known.requires) in
    let h2 = attn-qk-higham-bound known.args.hd known.args.abs_sum_u (omega known.requires) in
    let h3 = nat-mul-le-both known.args.b_tile 16 known.args.r_gqa 4 (omega known.requires) (omega known.requires) in
    let h4 = nat-mul-le-both known.args.tk 32 known.args.hd 128 (omega known.requires) (omega known.requires) in
    grind_qf (h1, h2, h3, h4)

pub q4_0_decode_block_guard-returns {𝓁} : q4_0_decode_block_guard-returns-goal {𝓁}
q4_0_decode_block_guard-returns known = grind
"""

(BASE / "SharedPrefixKvBounds.antt").write_text(ANTT_BOUNDS)
(BASE / "shared_prefix_kv.rt").write_text(RT_SOURCE)
(BASE / "Lib.antt").write_text(LIB_ANTT)

def run_step(subcmd, in_files, out_file, log_file, extra=None):
    cmd = [
        R, subcmd, "--threads", "1", "--crate-name", "shared_prefix_kv",
        "--library-crates", "core",
        *logic_args,
        "--output", str(out_file),
    ]
    if extra:
        cmd += extra
    cmd += [str(x) for x in in_files]
    t0 = time.monotonic()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.monotonic() - t0, 2)
    pathlib.Path(log_file).write_text((p.stdout or "") + "\n" + (p.stderr or ""))
    return p.returncode, dt, (p.stderr or p.stdout or "")[-1400:]

thm_extra = [
    "--interface", CORE_RTI,
    "--contracts", CORE_CTR,
    "--antt", f"Lib.antt={BASE}/Lib.antt",
    "--antt", f"SharedPrefixKvBounds.antt={BASE}/SharedPrefixKvBounds.antt",
]

rc_thm, dt_thm, log_thm = run_step("theorem", [BASE / "shared_prefix_kv.rt"], BASE / "shared_prefix_kv.theorem", BASE / "positive-theorem.log", thm_extra)
print(f"POSITIVE theorem: rc={rc_thm} ({dt_thm}s)", flush=True)
if rc_thm != 0:
    print(log_thm)
    raise SystemExit(1)

rc_typ, dt_typ, log_typ = run_step("typing", [BASE / "shared_prefix_kv.theorem"], BASE / "shared_prefix_kv.typing", BASE / "positive-typing.log", thm_extra)
print(f"POSITIVE typing:  rc={rc_typ} ({dt_typ}s)", flush=True)
if rc_typ != 0:
    print(log_typ)
    raise SystemExit(1)

rc_ver, dt_ver, log_ver = run_step("verdict", [CORE_THM, BASE / "shared_prefix_kv.theorem"], BASE / "shared_prefix_kv.elf", BASE / "positive-verdict.log")
print(f"POSITIVE verdict (ZERO --unproved!): rc={rc_ver} ({dt_ver}s)", flush=True)
if rc_ver != 0:
    print(log_ver)
    raise SystemExit(1)

elf_p = BASE / "shared_prefix_kv.elf"
elf_p.chmod(0o755)
p_run = subprocess.run([str(elf_p)], text=True, capture_output=True)
print(f"NATIVE EXECUTABLE ./shared_prefix_kv.elf: rc={p_run.returncode}", flush=True)
assert p_run.returncode == 0

mutants = {
    "mutant_cross_agent_alias": RT_SOURCE.replace("× a1 < a2 × a2 < n_agents", "× a1 ≤ a2 × a2 < n_agents"),
    "mutant_prefix_tail_overlap": RT_SOURCE.replace("× p_bytes ≤ tail_base", "× 0 ≤ tail_base"),
    "mutant_chunk_rounddown": RT_SOURCE.replace("let n_chunks = (prefix_len + chunk_sz - 1) / chunk_sz;", "let n_chunks = prefix_len / chunk_sz;"),
    "mutant_splitk_both_empty": RT_SOURCE.replace("× 1 ≤ w_pref_u * z_pref_u + w_tail_u * z_tail_u", "× 0 ≤ w_pref_u * z_pref_u + w_tail_u * z_tail_u"),
    "mutant_kv_append_oob": RT_SOURCE.replace("× 1 ≤ tail_cap × tail_cap ≤ 4096 × pos_tail < tail_cap", "× 1 ≤ tail_cap × tail_cap ≤ 4096 × pos_tail ≤ tail_cap"),
    "mutant_higham_bad_hd": RT_SOURCE.replace("× 1 ≤ hd × hd ≤ 128\n        × abs_sum_u", "× 1 ≤ hd × hd ≤ 256\n        × abs_sum_u"),
    "mutant_smem_overflow": RT_SOURCE.replace("× 1 ≤ tk × tk ≤ 32", "× 1 ≤ tk × tk ≤ 256"),
    "mutant_bw_false_b1": RT_SOURCE.replace("requires { 2 ≤ n_agents × n_agents ≤ 64", "requires { 1 ≤ n_agents × n_agents ≤ 64"),
}

mutant_results = {}
for mname, msrc in mutants.items():
    assert msrc != RT_SOURCE, f"mutant {mname} did not change source!"
    mp = BASE / f"{mname}.rt"
    mp.write_text(msrc)
    rc_m, dt_m, log_m = run_step("theorem", [mp], BASE / f"{mname}.theorem", BASE / f"{mname}.log", thm_extra)
    rejected = (rc_m != 0)
    mutant_results[mname] = {"rc": rc_m, "rejected": rejected, "elapsed_sec": dt_m}
    print(f"MUTANT {mname}: rc={rc_m} rejected={rejected} ({dt_m}s)", flush=True)
    assert rejected, f"SECURITY FAILURE: mutant {mname} was NOT rejected!"

receipt = {
    "schema": "rattle-shared-prefix-kv-sm75-proof-v1",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "unproved_flag_used": False,
    "positive": {
        "theorem_rc": rc_thm, "theorem_sec": dt_thm,
        "typing_rc": rc_typ, "typing_sec": dt_typ,
        "verdict_rc": rc_ver, "verdict_sec": dt_ver,
        "native_elf_rc": p_run.returncode,
        "native_elf_bytes": elf_p.stat().st_size,
        "native_elf_sha256": hashlib.sha256(elf_p.read_bytes()).hexdigest(),
        "antt_sha256": hashlib.sha256((BASE / "SharedPrefixKvBounds.antt").read_bytes()).hexdigest(),
        "rt_sha256": hashlib.sha256((BASE / "shared_prefix_kv.rt").read_bytes()).hexdigest(),
    },
    "negative_mutants": mutant_results,
    "mutants_rejected": f"{sum(1 for v in mutant_results.values() if v['rejected'])}/{len(mutant_results)}",
}
(BASE / "PROOF_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("ALL_PROOFS_AND_8_MUTANTS_PASSED!")
