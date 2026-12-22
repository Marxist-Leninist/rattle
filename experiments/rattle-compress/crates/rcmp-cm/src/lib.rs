//! Mode 3 (`CM`): PAQ/ZPAQ-class Bit-Level Logistic Context Mixer + Long-Range Match Model + SSE.
//!
//! Uses a compact 1-byte-per-slot PAQ-style `(n0, n1)` finite-state machine + per-model
//! adaptive StateMap (`256` states -> 12-bit probabilities) across 12 orthogonal predictors:
//!   0. Order-0 (`c0`)
//!   1. Order-1 (`prev1, c0`)
//!   2. Order-2 (`prev2..1, c0`, 2M slots)
//!   3. Order-3 (`prev3..1, c0`, 4M slots)
//!   4. Order-4 (`prev4..1, c0`, 4M slots)
//!   5. Order-5 (`prev5..1, c0`, 4M slots)
//!   6. Order-6 (`prev6..1, c0`, 4M slots)
//!   7. Order-8 (`prev8..1, c0`, 4M slots)
//!   8. Word / Identifier model (current + previous ASCII identifier hash, 2M slots)
//!   9. Sparse model (`(prev4, prev2, prev1_hi)`, 1M slots)
//!  10. Stride-4 / alignment model (`(prev4, prev8_hi, pos & 3, prev1_hi)` for ELF/tables, 2M slots)
//!  11. Long-Range Match model (4 MiB sliding window, 7-byte + 4-byte hash tables + backward match probe)
//!
//! Combined via a 512-context integer logistic mixer and a squash-calibrated two-context SSE (APM).
//! 100% deterministic pure integer arithmetic (`#![forbid(unsafe_code)]`, zero floats, zero deps),
//! bit-exact wire-compatible with the native Rattle (`.rt`) implementation.

#![forbid(unsafe_code)]

use rcmp_core::{Error, LogisticTables, PROB_HALF, RangeDecoder, RangeEncoder};

const NUM_MODELS: usize = 12;
const MIXER_CONTEXTS: usize = 512;

const O2_MASK: usize = (1 << 22) - 1; // 4M x 1B = 4 MiB
const O3_MASK: usize = (1 << 23) - 1; // 8M x 1B = 8 MiB
const O4_MASK: usize = (1 << 23) - 1; // 8M x 1B = 8 MiB
const O5_MASK: usize = (1 << 23) - 1; // 8M x 1B = 8 MiB
const O6_MASK: usize = (1 << 23) - 1; // 8M x 1B = 8 MiB
const O8_MASK: usize = (1 << 22) - 1; // 4M x 1B = 4 MiB
const WORD_MASK: usize = (1 << 21) - 1; // 2M x 1B = 2 MiB
const SPARSE_MASK: usize = (1 << 20) - 1; // 1M x 1B = 1 MiB
const STRIDE_MASK: usize = (1 << 21) - 1; // 2M x 1B = 2 MiB

const MATCH_WIN_MASK: usize = (1 << 22) - 1; // 4 MiB ring buffer
const MATCH_H7_MASK: usize = (1 << 21) - 1; // 2M entries
const MATCH_H4_MASK: usize = (1 << 20) - 1; // 1M entries

/// Compact 256-state `(n0, n1)` bit-history automaton (PAQ-style).
struct BitStateTable {
    next: [[u8; 2]; 256],
    init_prob: [u16; 256],
}

impl BitStateTable {
    fn build() -> Self {
        let mut pairs: Vec<(u16, u16)> = Vec::with_capacity(256);
        let mut grid = [[u8::MAX; 42]; 42];

        for sum in 0..=14u16 {
            for n0 in 0..=sum {
                let n1 = sum - n0;
                let id = pairs.len() as u8;
                pairs.push((n0, n1));
                grid[n0 as usize][n1 as usize] = id;
            }
        }
        for n0 in 15..=40u16 {
            let id = pairs.len() as u8;
            pairs.push((n0, 0));
            grid[n0 as usize][0] = id;
        }
        for n1 in 15..=40u16 {
            let id = pairs.len() as u8;
            pairs.push((0, n1));
            grid[0][n1 as usize] = id;
        }
        for hi in 14..=34u16 {
            let id0 = pairs.len() as u8;
            pairs.push((hi, 1));
            grid[hi as usize][1] = id0;
            let id1 = pairs.len() as u8;
            pairs.push((1, hi));
            grid[1][hi as usize] = id1;
        }
        for hi in 13..=33u16 {
            if pairs.len() < 256 {
                let id0 = pairs.len() as u8;
                pairs.push((hi, 2));
                grid[hi as usize][2] = id0;
            }
            if pairs.len() < 256 {
                let id1 = pairs.len() as u8;
                pairs.push((2, hi));
                grid[2][hi as usize] = id1;
            }
        }

        let find_closest = |mut n0: u16, mut n1: u16| -> u8 {
            loop {
                if (n0 as usize) < 42 && (n1 as usize) < 42 {
                    let g = grid[n0 as usize][n1 as usize];
                    if g != u8::MAX {
                        return g;
                    }
                }
                if n0 == 0 && n1 > 40 {
                    n1 = 40;
                } else if n1 == 0 && n0 > 40 {
                    n0 = 40;
                } else {
                    n0 = (n0 >> 1).max(u16::from(n0 > 0));
                    n1 = (n1 >> 1).max(u16::from(n1 > 0));
                }
            }
        };

        let mut next = [[0u8; 2]; 256];
        let mut init_prob = [PROB_HALF; 256];
        for (id, &(n0, n1)) in pairs.iter().enumerate() {
            let next0 = if n1 > 1 {
                find_closest(n0 + 1, (n1 >> 1).max(1))
            } else {
                find_closest(n0 + 1, n1)
            };
            let next1 = if n0 > 1 {
                find_closest((n0 >> 1).max(1), n1 + 1)
            } else {
                find_closest(n0, n1 + 1)
            };
            next[id][0] = next0;
            next[id][1] = next1;
            let num = (2 * (n0 as u32) + 1) * 4096;
            let den = 2 * ((n0 as u32) + (n1 as u32)) + 2;
            init_prob[id] = (num / den).clamp(1, 4095) as u16;
        }
        Self { next, init_prob }
    }
}

/// Adaptive StateMap: maps a `u8` bit-history state to a 12-bit P(bit == 0).
struct StateMap {
    probs: [u32; 256],
    counts: [u16; 256],
}

impl StateMap {
    fn new(table: &BitStateTable) -> Self {
        let mut probs = [0u32; 256];
        for i in 0..256 {
            probs[i] = (table.init_prob[i] as u32) << 8;
        }
        Self {
            probs,
            counts: [0; 256],
        }
    }

    #[inline(always)]
    fn predict(&self, state: u8) -> u16 {
        ((self.probs[state as usize] >> 8) as u16).clamp(1, 4095)
    }

    #[inline(always)]
    fn update(&mut self, state: u8, bit: u32) {
        let idx = state as usize;
        let c = self.counts[idx];
        if c < 1023 {
            self.counts[idx] = c + 1;
        }
        let p = self.probs[idx] as i32;
        let target = if bit == 0 { 4096i32 << 8 } else { 0i32 };
        let err = target - p;
        let shift = if c < 4 {
            3
        } else if c < 16 {
            4
        } else if c < 64 {
            5
        } else if c < 256 {
            6
        } else {
            7
        };
        let np = (p + (err >> shift)).clamp(256, (4095 << 8) + 255);
        self.probs[idx] = np as u32;
    }
}

#[inline(always)]
fn mix_hash(mut h: u64) -> usize {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    (h ^ (h >> 33)) as usize
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

struct CmEngine {
    tables: LogisticTables,
    bit_table: BitStateTable,
    // 1-byte state tables (11 context models)
    o0: [u8; 256],
    o1: Vec<u8>,
    o2: Vec<u8>,
    o3: Vec<u8>,
    o4: Vec<u8>,
    o5: Vec<u8>,
    o6: Vec<u8>,
    o8: Vec<u8>,
    word: Vec<u8>,
    sparse: Vec<u8>,
    stride: Vec<u8>,
    // Per-model adaptive StateMaps (models 0..10)
    smaps: Vec<StateMap>,
    // Rolling history
    buf: Vec<u8>,
    pos: usize,
    // Match model state
    match_h7: Vec<u32>,
    match_h4: Vec<u32>,
    match_pos: usize,
    match_len: usize,
    // Word hashes
    word_h: u32,
    prev_word_h: u32,
    // Context-indexed logistic mixer weights: [mctx][NUM_MODELS + 1]
    weights: Vec<[i32; NUM_MODELS + 1]>,
    // Two-stage squash-calibrated SSE / APM
    sse1: Vec<[u16; 33]>,
    sse2: Vec<[u16; 33]>,
    // Cached step indices/states for update
    states: [u8; 11],
    idxs: [usize; 11],
    x_vec: [i32; NUM_MODELS],
    mctx: usize,
    p_mix: u16,
    sse1_ctx: usize,
    sse1_bucket: usize,
    sse2_ctx: usize,
    sse2_bucket: usize,
}

impl CmEngine {
    fn new() -> Self {
        let tables = LogisticTables::build();
        let bit_table = BitStateTable::build();
        let mut smaps = Vec::with_capacity(11);
        for _ in 0..11 {
            smaps.push(StateMap::new(&bit_table));
        }
        let mut weights = vec![[0i32; NUM_MODELS + 1]; MIXER_CONTEXTS];
        let init_w: [i32; NUM_MODELS + 1] =
            [150, 280, 380, 460, 500, 480, 440, 380, 360, 220, 220, 660, 0];
        for w in &mut weights {
            *w = init_w;
        }
        let mut sse1 = vec![[PROB_HALF; 33]; 256];
        let mut sse2 = vec![[PROB_HALF; 33]; 256];
        for b in 0..33 {
            let logit = (b as i32) * 128 - 2048;
            let p = tables.squash_val(logit);
            for row in &mut sse1 {
                row[b] = p;
            }
            for row in &mut sse2 {
                row[b] = p;
            }
        }
        Self {
            tables,
            bit_table,
            o0: [0u8; 256],
            o1: vec![0u8; 65536],
            o2: vec![0u8; O2_MASK + 1],
            o3: vec![0u8; O3_MASK + 1],
            o4: vec![0u8; O4_MASK + 1],
            o5: vec![0u8; O5_MASK + 1],
            o6: vec![0u8; O6_MASK + 1],
            o8: vec![0u8; O8_MASK + 1],
            word: vec![0u8; WORD_MASK + 1],
            sparse: vec![0u8; SPARSE_MASK + 1],
            stride: vec![0u8; STRIDE_MASK + 1],
            smaps,
            buf: vec![0u8; MATCH_WIN_MASK + 1],
            pos: 0,
            match_h7: vec![u32::MAX; MATCH_H7_MASK + 1],
            match_h4: vec![u32::MAX; MATCH_H4_MASK + 1],
            match_pos: 0,
            match_len: 0,
            word_h: 0,
            prev_word_h: 0,
            weights,
            sse1,
            sse2,
            states: [0; 11],
            idxs: [0; 11],
            x_vec: [0; NUM_MODELS],
            mctx: 0,
            p_mix: PROB_HALF,
            sse1_ctx: 0,
            sse1_bucket: 16,
            sse2_ctx: 0,
            sse2_bucket: 16,
        }
    }

    #[inline(always)]
    fn prev(&self, back: usize) -> u8 {
        if self.pos >= back {
            self.buf[(self.pos - back) & MATCH_WIN_MASK]
        } else {
            0
        }
    }

    fn begin_byte(&mut self) -> [u64; 9] {
        let b1 = self.prev(1) as u64;
        let b2 = self.prev(2) as u64;
        let b3 = self.prev(3) as u64;
        let b4 = self.prev(4) as u64;
        let b5 = self.prev(5) as u64;
        let b6 = self.prev(6) as u64;
        let b7 = self.prev(7) as u64;
        let b8 = self.prev(8) as u64;

        let h2 = (b2 << 8) | b1;
        let h3 = (b3 << 16) | h2;
        let h4 = (b4 << 24) | h3;
        let h5 = (b5 << 32) | h4;
        let h6 = (b6 << 40) | h5;
        let h7 = (b7 << 48) | h6;
        let h8 = (b8 << 56) | h7;
        let hw = ((self.prev_word_h as u64) << 32) | (self.word_h as u64);
        let hs = (b4 << 24) | (b2 << 8) | (b1 & 0xC0);
        let hst = (b4 << 24) | ((b8 & 0xF0) << 12) | ((b1 & 0xF0) << 4) | ((self.pos as u64) & 3);

        // Maintain / lookup long-range match
        if self.match_len > 0 {
            self.match_pos += 1;
            if self.match_len < 255 {
                self.match_len += 1;
            }
        }
        if self.match_len == 0 && self.pos >= 7 {
            let k7 = mix_hash(h7) & MATCH_H7_MASK;
            let cand7 = self.match_h7[k7] as usize;
            if cand7 != u32::MAX as usize
                && self.pos > cand7
                && self.pos - cand7 < MATCH_WIN_MASK - 16
                && self.buf[(cand7 - 1) & MATCH_WIN_MASK] == b1 as u8
                && self.buf[(cand7 - 2) & MATCH_WIN_MASK] == b2 as u8
                && self.buf[(cand7 - 3) & MATCH_WIN_MASK] == b3 as u8
                && self.buf[(cand7 - 4) & MATCH_WIN_MASK] == b4 as u8
            {
                let mut ml = 4usize;
                while ml < 64 && ml < cand7 && ml < self.pos {
                    if self.buf[(cand7 - 1 - ml) & MATCH_WIN_MASK]
                        != self.buf[(self.pos - 1 - ml) & MATCH_WIN_MASK]
                    {
                        break;
                    }
                    ml += 1;
                }
                self.match_pos = cand7;
                self.match_len = ml;
            } else {
                let k4 = mix_hash(h4) & MATCH_H4_MASK;
                let cand4 = self.match_h4[k4] as usize;
                if cand4 != u32::MAX as usize
                    && self.pos > cand4
                    && self.pos - cand4 < MATCH_WIN_MASK - 16
                    && self.buf[(cand4 - 1) & MATCH_WIN_MASK] == b1 as u8
                    && self.buf[(cand4 - 2) & MATCH_WIN_MASK] == b2 as u8
                    && self.buf[(cand4 - 3) & MATCH_WIN_MASK] == b3 as u8
                    && self.buf[(cand4 - 4) & MATCH_WIN_MASK] == b4 as u8
                {
                    let mut ml = 4usize;
                    while ml < 32 && ml < cand4 && ml < self.pos {
                        if self.buf[(cand4 - 1 - ml) & MATCH_WIN_MASK]
                            != self.buf[(self.pos - 1 - ml) & MATCH_WIN_MASK]
                        {
                            break;
                        }
                        ml += 1;
                    }
                    self.match_pos = cand4;
                    self.match_len = ml;
                }
            }
        }
        [h2, h3, h4, h5, h6, h8, hw, hs, hst]
    }

    fn finish_byte(&mut self, byte: u8) {
        if self.pos >= 7 {
            let h7 = ((self.prev(7) as u64) << 48)
                | ((self.prev(6) as u64) << 40)
                | ((self.prev(5) as u64) << 32)
                | ((self.prev(4) as u64) << 24)
                | ((self.prev(3) as u64) << 16)
                | ((self.prev(2) as u64) << 8)
                | (self.prev(1) as u64);
            let h4 = h7 & 0xFFFF_FFFF;
            self.match_h7[mix_hash(h7) & MATCH_H7_MASK] = self.pos as u32;
            self.match_h4[mix_hash(h4) & MATCH_H4_MASK] = self.pos as u32;
        }
        if self.match_len > 0 && self.buf[self.match_pos & MATCH_WIN_MASK] != byte {
            self.match_len = 0;
        }
        self.buf[self.pos & MATCH_WIN_MASK] = byte;
        self.pos += 1;

        if is_word_byte(byte) {
            let lc = byte.to_ascii_lowercase() as u32;
            self.word_h = self.word_h.wrapping_mul(16777619) ^ lc;
        } else if self.word_h != 0 {
            self.prev_word_h = self.word_h;
            self.word_h = 0;
        }
    }

    #[inline(always)]
    fn predict_bit(&mut self, c0: usize, bit_pos: usize, b1: usize, hashes: &[u64; 9]) -> u16 {
        let c0_64 = c0 as u64;
        let i0 = c0;
        let i1 = (b1 << 8) | c0;
        let i2 = mix_hash((hashes[0] << 8) | c0_64) & O2_MASK;
        let i3 = mix_hash((hashes[1] << 8) | c0_64) & O3_MASK;
        let i4 = mix_hash((hashes[2] << 8) | c0_64) & O4_MASK;
        let i5 = mix_hash(hashes[3] ^ c0_64.wrapping_mul(0x9E37_79B9_7F4A_7C15)) & O5_MASK;
        let i6 = mix_hash(hashes[4] ^ c0_64.wrapping_mul(0xA076_1D64_78BD_642F)) & O6_MASK;
        let i8 = mix_hash(hashes[5] ^ c0_64.wrapping_mul(0xD1B5_4A32_D192_ED03)) & O8_MASK;
        let iw = mix_hash(hashes[6] ^ c0_64.wrapping_mul(0xBF58_476D_1CE4_E5B9)) & WORD_MASK;
        let is = mix_hash((hashes[7] << 8) | c0_64) & SPARSE_MASK;
        let ist = mix_hash((hashes[8] << 8) | c0_64) & STRIDE_MASK;

        self.idxs = [i0, i1, i2, i3, i4, i5, i6, i8, iw, is, ist];
        self.states = [
            self.o0[i0],
            self.o1[i1],
            self.o2[i2],
            self.o3[i3],
            self.o4[i4],
            self.o5[i5],
            self.o6[i6],
            self.o8[i8],
            self.word[iw],
            self.sparse[is],
            self.stride[ist],
        ];

        let t = &self.tables;
        let mut m = 0usize;
        while m < 11 {
            let p = self.smaps[m].predict(self.states[m]);
            self.x_vec[m] = t.stretch_val(p);
            m += 1;
        }

        // Model 11: Long-range Match Model
        let pm = if self.match_len > 0 {
            let mb = self.buf[self.match_pos & MATCH_WIN_MASK] as usize;
            let expected_prefix = (mb >> (8 - bit_pos)) | (1 << bit_pos);
            if expected_prefix == c0 {
                let mbit = (mb >> (7 - bit_pos)) & 1;
                let ml = self.match_len.min(128) as u32;
                let tail = (2048 / (ml + 1)).clamp(1, 2047) as u16;
                if mbit == 0 { 4096 - tail } else { tail }
            } else {
                self.match_len = 0;
                PROB_HALF
            }
        } else {
            PROB_HALF
        };
        self.x_vec[11] = t.stretch_val(pm);

        let match_flag = if self.match_len >= 12 {
            3
        } else if self.match_len >= 7 {
            2
        } else if self.match_len >= 4 {
            1
        } else {
            0
        };
        self.mctx = ((b1 >> 4) << 5) | (bit_pos << 2) | match_flag;
        let w = &self.weights[self.mctx];
        let mut dot = (w[NUM_MODELS] as i64) << 8;
        let mut i = 0usize;
        while i < NUM_MODELS {
            dot += (w[i] as i64) * (self.x_vec[i] as i64);
            i += 1;
        }
        let logit = ((dot >> 12) as i32).clamp(-2047, 2047);
        self.p_mix = t.squash_val(logit);

        // Two-context squash-calibrated SSE / APM interpolation
        let shifted = (logit + 2048).clamp(0, 4095) as u32;
        let bucket = (shifted >> 7) as usize;
        let frac = shifted & 127;

        self.sse1_ctx = c0;
        self.sse1_bucket = bucket;
        let s10 = self.sse1[c0][bucket] as u32;
        let s11 = self.sse1[c0][bucket + 1] as u32;
        let p_sse1 = ((s10 * (128 - frac) + s11 * frac + 64) >> 7).clamp(1, 4095);

        let c2 = ((b1 >> 4) << 4) | (bit_pos << 1) | usize::from(self.match_len >= 4);
        self.sse2_ctx = c2;
        self.sse2_bucket = bucket;
        let s20 = self.sse2[c2][bucket] as u32;
        let s21 = self.sse2[c2][bucket + 1] as u32;
        let p_sse2 = ((s20 * (128 - frac) + s21 * frac + 64) >> 7).clamp(1, 4095);

        (((self.p_mix as u32) + 2 * p_sse1 + p_sse2 + 2) >> 2).clamp(1, 4095) as u16
    }

    #[inline(always)]
    fn update_bit(&mut self, bit: u32) {
        let b_idx = bit as usize;
        let mut m = 0usize;
        while m < 11 {
            self.smaps[m].update(self.states[m], bit);
            m += 1;
        }
        let nt = &self.bit_table.next;
        self.o0[self.idxs[0]] = nt[self.states[0] as usize][b_idx];
        self.o1[self.idxs[1]] = nt[self.states[1] as usize][b_idx];
        self.o2[self.idxs[2]] = nt[self.states[2] as usize][b_idx];
        self.o3[self.idxs[3]] = nt[self.states[3] as usize][b_idx];
        self.o4[self.idxs[4]] = nt[self.states[4] as usize][b_idx];
        self.o5[self.idxs[5]] = nt[self.states[5] as usize][b_idx];
        self.o6[self.idxs[6]] = nt[self.states[6] as usize][b_idx];
        self.o8[self.idxs[7]] = nt[self.states[7] as usize][b_idx];
        self.word[self.idxs[8]] = nt[self.states[8] as usize][b_idx];
        self.sparse[self.idxs[9]] = nt[self.states[9] as usize][b_idx];
        self.stride[self.idxs[10]] = nt[self.states[10] as usize][b_idx];

        let target = if bit == 0 { 4096i32 } else { 0i32 };
        let err = target - (self.p_mix as i32);
        let w = &mut self.weights[self.mctx];
        let mut i = 0usize;
        while i < NUM_MODELS {
            let delta = ((err as i64 * self.x_vec[i] as i64) >> 15) as i32;
            w[i] = (w[i] + delta).clamp(-32768, 32767);
            i += 1;
        }
        w[NUM_MODELS] = (w[NUM_MODELS] + (err >> 7)).clamp(-32768, 32767);

        let update_bin = |val: &mut u16| {
            let p = *val as u32;
            let np = if bit == 0 {
                p + ((4096 - p) >> 5)
            } else {
                p - (p >> 5)
            };
            *val = np.clamp(1, 4095) as u16;
        };
        update_bin(&mut self.sse1[self.sse1_ctx][self.sse1_bucket]);
        update_bin(&mut self.sse1[self.sse1_ctx][self.sse1_bucket + 1]);
        update_bin(&mut self.sse2[self.sse2_ctx][self.sse2_bucket]);
        update_bin(&mut self.sse2[self.sse2_ctx][self.sse2_bucket + 1]);
    }
}

/// Compress raw bytes using Mode 3 (`CM`).
pub fn compress_payload(data: &[u8]) -> Vec<u8> {
    let mut enc = RangeEncoder::with_capacity(data.len() / 3 + 64);
    if data.is_empty() {
        return enc.finish();
    }
    let mut cm = CmEngine::new();
    for &byte in data {
        let b1 = cm.prev(1) as usize;
        let hashes = cm.begin_byte();
        let mut c0 = 1usize;
        for bit_pos in 0..8 {
            let bit = ((byte >> (7 - bit_pos)) & 1) as u32;
            let p = cm.predict_bit(c0, bit_pos, b1, &hashes);
            enc.encode_bit(p, bit);
            cm.update_bit(bit);
            c0 = (c0 << 1) | (bit as usize);
        }
        cm.finish_byte(byte);
    }
    enc.finish()
}

/// Decompress Mode 3 (`CM`) payload into `orig_len` bytes.
pub fn decompress_payload(payload: &[u8], orig_len: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(orig_len);
    if orig_len == 0 {
        return Ok(out);
    }
    let mut dec = RangeDecoder::new(payload)?;
    let mut cm = CmEngine::new();
    for _ in 0..orig_len {
        let b1 = cm.prev(1) as usize;
        let hashes = cm.begin_byte();
        let mut c0 = 1usize;
        for bit_pos in 0..8 {
            let p = cm.predict_bit(c0, bit_pos, b1, &hashes);
            let bit = dec.decode_bit(p);
            cm.update_bit(bit);
            c0 = (c0 << 1) | (bit as usize);
        }
        let byte = (c0 & 0xFF) as u8;
        cm.finish_byte(byte);
        out.push(byte);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cm_roundtrip_and_ratio() {
        let text = b"PubMed abstract: solriamfetol and pitolisant efficacy in adult narcolepsy patients. ".repeat(200);
        let comp = compress_payload(&text);
        let dec = decompress_payload(&comp, text.len()).unwrap();
        assert_eq!(text, dec);
        assert!(comp.len() * 15 < text.len(), "expected >15x on repetitive text, got {} vs {}", comp.len(), text.len());
    }
}
