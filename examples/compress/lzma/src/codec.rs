// Copyright 2026 Scott / SG Rattle Compression Contributors
// SPDX-License-Identifier: Apache-2.0

//! Pure, zero-`unsafe` LZMA (`.lzma` FORMAT_ALONE) encoder and decoder in the
//! Rattle Rust dialect (also compiles cleanly under standard `rustc`/`cargo`).
//!
//! Interoperable bit-for-bit with `xz --format=lzma` and `lzma` (Igor Pavlov's
//! public-domain LZMA format specification):
//! - 13-byte header (`lc=3, lp=0, pb=2` -> `0x5d`, `dict_size: u32 LE`, `orig_len: u64 LE`)
//! - 32-bit binary range coder with 11-bit adaptive probabilities
//! - 12-state Markov context model, matched-byte literal coding, 4-slot rep-distance cache
//! - Multi-MB dictionary (up to 16 MiB), 3+4-byte hash chains, bit-cost pricing, and lazy matching

const K_TOP_VALUE: u32 = 1 << 24;
const K_BIT_MODEL_TOTAL: u32 = 2048;
const K_NUM_MOVE_BITS: u32 = 5;
const K_PROB_INIT: u16 = 1024;
const K_NUM_STATES: usize = 12;
const K_MIN_MATCH: usize = 2;
const K_MAX_MATCH: usize = 273;
const K_DEFAULT_LC: u8 = 3;
const K_DEFAULT_LP: u8 = 0;
const K_DEFAULT_PB: u8 = 2;
const K_PROPS_DEFAULT: u8 = (K_DEFAULT_PB * 5 + K_DEFAULT_LP) * 9 + K_DEFAULT_LC; // 0x5d

/// Bit-cost table for probability `p >> 4` (1/16-bit units; `price(1024) = 16`).
/// Precomputed from `-16 * log2((i * 16 + 8) / 2048.0)` for `i in 0..128`.
const PROB_PRICES: [u32; 128] = [
    128, 103, 91, 84, 78, 73, 69, 66, 63, 61, 58, 56, 54, 52, 51, 49,
    48, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 34, 33,
    32, 31, 31, 30, 29, 29, 28, 28, 27, 26, 26, 25, 25, 24, 24, 23,
    23, 22, 22, 22, 21, 21, 20, 20, 19, 19, 19, 18, 18, 17, 17, 17,
    16, 16, 16, 15, 15, 15, 14, 14, 14, 13, 13, 13, 12, 12, 12, 11,
    11, 11, 11, 10, 10, 10, 10,  9,  9,  9,  9,  8,  8,  8,  8,  7,
     7,  7,  7,  6,  6,  6,  6,  5,  5,  5,  5,  4,  4,  4,  4,  3,
     3,  3,  3,  3,  2,  2,  2,  2,  2,  1,  1,  1,  1,  1,  0,  0,
];

fn bit_price(prob: u16, bit: u32) -> u32 {
    let idx = if bit == 0 {
        (prob as usize) >> 4
    } else {
        ((K_BIT_MODEL_TOTAL as usize) - (prob as usize)) >> 4
    };
    PROB_PRICES[if idx < 128 { idx } else { 127 }]
}

fn state_update_char(state: usize) -> usize {
    if state < 4 {
        0
    } else if state < 10 {
        state - 3
    } else {
        state - 6
    }
}

fn state_update_match(state: usize) -> usize {
    if state < 7 { 7 } else { 10 }
}

fn state_update_rep(state: usize) -> usize {
    if state < 7 { 8 } else { 11 }
}

fn state_update_short_rep(state: usize) -> usize {
    if state < 7 { 9 } else { 11 }
}

fn len_to_pos_state(len_m2: usize) -> usize {
    if len_m2 < 4 { len_m2 } else { 3 }
}

fn get_pos_slot(dist: u32) -> usize {
    if dist < 4 {
        return dist as usize;
    }
    let msb = 31 - dist.leading_zeros();
    ((msb << 1) + ((dist >> (msb - 1)) & 1)) as usize
}

// ---------------------------------------------------------------------------
// Range Encoder & Decoder
// ---------------------------------------------------------------------------

struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl RangeEncoder {
    fn new(capacity: usize) -> RangeEncoder {
        RangeEncoder {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(capacity),
        }
    }

    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u32;
        if (self.low as u32) < 0xFF00_0000 || low_hi != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(low_hi as u8));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    fn encode_bit(&mut self, prob: &mut u16, bit: u32) {
        let p = *prob as u32;
        let bound = (self.range >> 11) * p;
        if bit == 0 {
            self.range = bound;
            *prob = (p + ((K_BIT_MODEL_TOTAL - p) >> K_NUM_MOVE_BITS)) as u16;
        } else {
            self.low += bound as u64;
            self.range -= bound;
            *prob = (p - (p >> K_NUM_MOVE_BITS)) as u16;
        }
        if self.range < K_TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    fn encode_bit_tree(&mut self, probs: &mut [u16], num_bits: u32, symbol: u32) {
        let mut m: usize = 1;
        let mut i = num_bits;
        while i > 0 {
            i -= 1;
            let bit = (symbol >> i) & 1;
            self.encode_bit(&mut probs[m], bit);
            m = (m << 1) | (bit as usize);
        }
    }

    fn encode_bit_tree_reverse(&mut self, probs: &mut [u16], start: usize, num_bits: u32, mut symbol: u32) {
        let mut m: usize = 1;
        let mut i = 0;
        while i < num_bits {
            let bit = symbol & 1;
            self.encode_bit(&mut probs[start + m], bit);
            m = (m << 1) | (bit as usize);
            symbol >>= 1;
            i += 1;
        }
    }

    fn encode_direct_bits(&mut self, val: u32, num_bits: u32) {
        let mut i = num_bits;
        while i > 0 {
            i -= 1;
            self.range >>= 1;
            if ((val >> i) & 1) != 0 {
                self.low += self.range as u64;
            }
            if self.range < K_TOP_VALUE {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }

    fn finish(&mut self) {
        let mut i = 0;
        while i < 5 {
            self.shift_low();
            i += 1;
        }
    }
}

struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
    eof_overread: usize,
}

impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8]) -> Option<RangeDecoder<'a>> {
        if data.len() < 5 || data[0] != 0 {
            return None;
        }
        let code = ((data[1] as u32) << 24)
            | ((data[2] as u32) << 16)
            | ((data[3] as u32) << 8)
            | (data[4] as u32);
        Some(RangeDecoder {
            data,
            pos: 5,
            range: 0xFFFF_FFFF,
            code,
            eof_overread: 0,
        })
    }

    fn read_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            self.eof_overread += 1;
            0
        }
    }

    fn normalize(&mut self) {
        if self.range < K_TOP_VALUE {
            self.range <<= 8;
            let b = self.read_byte();
            self.code = (self.code << 8) | (b as u32);
        }
    }

    fn decode_bit(&mut self, prob: &mut u16) -> u32 {
        let p = *prob as u32;
        let bound = (self.range >> 11) * p;
        let bit = if self.code < bound {
            self.range = bound;
            *prob = (p + ((K_BIT_MODEL_TOTAL - p) >> K_NUM_MOVE_BITS)) as u16;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob = (p - (p >> K_NUM_MOVE_BITS)) as u16;
            1
        };
        self.normalize();
        bit
    }

    fn decode_bit_tree(&mut self, probs: &mut [u16], num_bits: u32) -> u32 {
        let mut m: usize = 1;
        let mut i = 0;
        while i < num_bits {
            let bit = self.decode_bit(&mut probs[m]);
            m = (m << 1) | (bit as usize);
            i += 1;
        }
        (m as u32) - (1u32 << num_bits)
    }

    fn decode_bit_tree_reverse(&mut self, probs: &mut [u16], start: usize, num_bits: u32) -> u32 {
        let mut m: usize = 1;
        let mut sym: u32 = 0;
        let mut i = 0;
        while i < num_bits {
            let bit = self.decode_bit(&mut probs[start + m]);
            m = (m << 1) | (bit as usize);
            sym |= bit << i;
            i += 1;
        }
        sym
    }

    fn decode_direct_bits(&mut self, num_bits: u32) -> u32 {
        let mut res: u32 = 0;
        let mut i = num_bits;
        while i > 0 {
            i -= 1;
            self.range >>= 1;
            if self.code >= self.range {
                self.code -= self.range;
                res = (res << 1) | 1;
            } else {
                res <<= 1;
            }
            self.normalize();
        }
        res
    }
}

// ---------------------------------------------------------------------------
// Length Coder
// ---------------------------------------------------------------------------

struct LenCoder {
    choice: u16,
    choice2: u16,
    low: Vec<u16>,  // 16 * 8
    mid: Vec<u16>,  // 16 * 8
    high: Vec<u16>, // 256
}

impl LenCoder {
    fn new() -> LenCoder {
        LenCoder {
            choice: K_PROB_INIT,
            choice2: K_PROB_INIT,
            low: vec![K_PROB_INIT; 16 * 8],
            mid: vec![K_PROB_INIT; 16 * 8],
            high: vec![K_PROB_INIT; 256],
        }
    }

    fn encode(&mut self, rc: &mut RangeEncoder, len_m2: usize, pos_state: usize) {
        if len_m2 < 8 {
            rc.encode_bit(&mut self.choice, 0);
            let base = pos_state * 8;
            rc.encode_bit_tree(&mut self.low[base..base + 8], 3, len_m2 as u32);
        } else {
            rc.encode_bit(&mut self.choice, 1);
            if len_m2 < 16 {
                rc.encode_bit(&mut self.choice2, 0);
                let base = pos_state * 8;
                rc.encode_bit_tree(&mut self.mid[base..base + 8], 3, (len_m2 - 8) as u32);
            } else {
                rc.encode_bit(&mut self.choice2, 1);
                rc.encode_bit_tree(&mut self.high[..256], 8, (len_m2 - 16) as u32);
            }
        }
    }

    fn price(&self, len_m2: usize, pos_state: usize) -> u32 {
        if len_m2 < 8 {
            let base = pos_state * 8;
            bit_price(self.choice, 0) + tree_price(&self.low[base..base + 8], 3, len_m2 as u32)
        } else if len_m2 < 16 {
            let base = pos_state * 8;
            bit_price(self.choice, 1)
                + bit_price(self.choice2, 0)
                + tree_price(&self.mid[base..base + 8], 3, (len_m2 - 8) as u32)
        } else {
            bit_price(self.choice, 1)
                + bit_price(self.choice2, 1)
                + tree_price(&self.high[..256], 8, (len_m2 - 16) as u32)
        }
    }

    fn decode(&mut self, rc: &mut RangeDecoder<'_>, pos_state: usize) -> usize {
        if rc.decode_bit(&mut self.choice) == 0 {
            let base = pos_state * 8;
            rc.decode_bit_tree(&mut self.low[base..base + 8], 3) as usize
        } else if rc.decode_bit(&mut self.choice2) == 0 {
            let base = pos_state * 8;
            8 + rc.decode_bit_tree(&mut self.mid[base..base + 8], 3) as usize
        } else {
            16 + rc.decode_bit_tree(&mut self.high[..256], 8) as usize
        }
    }
}

fn tree_price(probs: &[u16], num_bits: u32, symbol: u32) -> u32 {
    let mut price = 0u32;
    let mut m: usize = 1;
    let mut i = num_bits;
    while i > 0 {
        i -= 1;
        let bit = (symbol >> i) & 1;
        price += bit_price(probs[m], bit);
        m = (m << 1) | (bit as usize);
    }
    price
}

fn rev_tree_price(probs: &[u16], start: usize, num_bits: u32, mut symbol: u32) -> u32 {
    let mut price = 0u32;
    let mut m: usize = 1;
    let mut i = 0;
    while i < num_bits {
        let bit = symbol & 1;
        price += bit_price(probs[start + m], bit);
        m = (m << 1) | (bit as usize);
        symbol >>= 1;
        i += 1;
    }
    price
}

// ---------------------------------------------------------------------------
// LZMA Probability Model
// ---------------------------------------------------------------------------

struct LzmaModel {
    lc: u8,
    pb_mask: usize,
    lp_mask: usize,
    is_match: Vec<u16>,     // 12 * 16
    is_rep: Vec<u16>,       // 12
    is_rep_g0: Vec<u16>,    // 12
    is_rep_g1: Vec<u16>,    // 12
    is_rep_g2: Vec<u16>,    // 12
    is_rep0_long: Vec<u16>, // 12 * 16
    lit_probs: Vec<u16>,    // (1 << (lc + lp)) * 0x300
    pos_slot: Vec<u16>,     // 4 * 64
    pos_special: Vec<u16>,  // 115
    pos_align: Vec<u16>,    // 16
    match_len: LenCoder,
    rep_len: LenCoder,
}

impl LzmaModel {
    fn new(lc: u8, lp: u8, pb: u8) -> LzmaModel {
        let lit_states = 1usize << ((lc + lp) as usize);
        LzmaModel {
            lc,
            pb_mask: (1usize << (pb as usize)) - 1,
            lp_mask: (1usize << (lp as usize)) - 1,
            is_match: vec![K_PROB_INIT; K_NUM_STATES * 16],
            is_rep: vec![K_PROB_INIT; K_NUM_STATES],
            is_rep_g0: vec![K_PROB_INIT; K_NUM_STATES],
            is_rep_g1: vec![K_PROB_INIT; K_NUM_STATES],
            is_rep_g2: vec![K_PROB_INIT; K_NUM_STATES],
            is_rep0_long: vec![K_PROB_INIT; K_NUM_STATES * 16],
            lit_probs: vec![K_PROB_INIT; lit_states * 0x300],
            pos_slot: vec![K_PROB_INIT; 4 * 64],
            pos_special: vec![K_PROB_INIT; 115],
            pos_align: vec![K_PROB_INIT; 16],
            match_len: LenCoder::new(),
            rep_len: LenCoder::new(),
        }
    }

    fn lit_offset(&self, pos: usize, prev_byte: u8) -> usize {
        let high = ((pos & self.lp_mask) << (self.lc as usize))
            | ((prev_byte as usize) >> (8 - (self.lc as usize)));
        high * 0x300
    }

    fn price_literal(&self, pos: usize, prev_byte: u8, state: usize, byte: u8, match_byte: u8) -> u32 {
        let base = self.lit_offset(pos, prev_byte);
        let probs = &self.lit_probs[base..base + 0x300];
        let mut price = 0u32;
        let mut sym = 1usize;
        if state >= 7 {
            let mut mb = match_byte as usize;
            let mut i = 8;
            while i > 0 {
                i -= 1;
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let bit = ((byte >> i) & 1) as u32;
                let idx = ((1 + mbit) << 8) + sym;
                price += bit_price(probs[idx], bit);
                sym = (sym << 1) | (bit as usize);
                if (mbit as u32) != bit {
                    while i > 0 {
                        i -= 1;
                        let b2 = ((byte >> i) & 1) as u32;
                        price += bit_price(probs[sym], b2);
                        sym = (sym << 1) | (b2 as usize);
                    }
                    break;
                }
            }
        } else {
            let mut i = 8;
            while i > 0 {
                i -= 1;
                let bit = ((byte >> i) & 1) as u32;
                price += bit_price(probs[sym], bit);
                sym = (sym << 1) | (bit as usize);
            }
        }
        price
    }

    fn encode_literal(&mut self, rc: &mut RangeEncoder, pos: usize, prev_byte: u8, state: usize, byte: u8, match_byte: u8) {
        let base = self.lit_offset(pos, prev_byte);
        let probs = &mut self.lit_probs[base..base + 0x300];
        let mut sym = 1usize;
        if state >= 7 {
            let mut mb = match_byte as usize;
            let mut i = 8;
            while i > 0 {
                i -= 1;
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let bit = ((byte >> i) & 1) as u32;
                let idx = ((1 + mbit) << 8) + sym;
                rc.encode_bit(&mut probs[idx], bit);
                sym = (sym << 1) | (bit as usize);
                if (mbit as u32) != bit {
                    while i > 0 {
                        i -= 1;
                        let b2 = ((byte >> i) & 1) as u32;
                        rc.encode_bit(&mut probs[sym], b2);
                        sym = (sym << 1) | (b2 as usize);
                    }
                    break;
                }
            }
        } else {
            let mut i = 8;
            while i > 0 {
                i -= 1;
                let bit = ((byte >> i) & 1) as u32;
                rc.encode_bit(&mut probs[sym], bit);
                sym = (sym << 1) | (bit as usize);
            }
        }
    }

    fn decode_literal(&mut self, rc: &mut RangeDecoder<'_>, pos: usize, prev_byte: u8, state: usize, match_byte: u8) -> u8 {
        let base = self.lit_offset(pos, prev_byte);
        let probs = &mut self.lit_probs[base..base + 0x300];
        let mut sym = 1usize;
        if state >= 7 {
            let mut mb = match_byte as usize;
            while sym < 0x100 {
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let bit = rc.decode_bit(&mut probs[((1 + mbit) << 8) + sym]) as usize;
                sym = (sym << 1) | bit;
                if mbit != bit {
                    break;
                }
            }
        }
        while sym < 0x100 {
            let bit = rc.decode_bit(&mut probs[sym]) as usize;
            sym = (sym << 1) | bit;
        }
        (sym - 0x100) as u8
    }

    fn price_dist(&self, dist: u32, len_m2: usize) -> u32 {
        let pstate = len_to_pos_state(len_m2);
        let slot = get_pos_slot(dist);
        let mut price = tree_price(&self.pos_slot[pstate * 64..(pstate + 1) * 64], 6, slot as u32);
        if slot >= 4 {
            let footer_bits = ((slot >> 1) - 1) as u32;
            let base = (2 | (slot & 1)) << (footer_bits as usize);
            let rem = dist - (base as u32);
            if slot < 14 {
                price += rev_tree_price(&self.pos_special, base - slot, footer_bits, rem);
            } else {
                price += (footer_bits - 4) * 16;
                price += rev_tree_price(&self.pos_align, 0, 4, rem & 0xF);
            }
        }
        price
    }

    fn encode_dist(&mut self, rc: &mut RangeEncoder, dist: u32, len_m2: usize) {
        let pstate = len_to_pos_state(len_m2);
        let slot = get_pos_slot(dist);
        rc.encode_bit_tree(&mut self.pos_slot[pstate * 64..(pstate + 1) * 64], 6, slot as u32);
        if slot >= 4 {
            let footer_bits = ((slot >> 1) - 1) as u32;
            let base = (2 | (slot & 1)) << (footer_bits as usize);
            let rem = dist - (base as u32);
            if slot < 14 {
                rc.encode_bit_tree_reverse(&mut self.pos_special, base - slot, footer_bits, rem);
            } else {
                rc.encode_direct_bits(rem >> 4, footer_bits - 4);
                rc.encode_bit_tree_reverse(&mut self.pos_align, 0, 4, rem & 0xF);
            }
        }
    }

    fn decode_dist(&mut self, rc: &mut RangeDecoder<'_>, len_m2: usize) -> u32 {
        let pstate = len_to_pos_state(len_m2);
        let slot = rc.decode_bit_tree(&mut self.pos_slot[pstate * 64..(pstate + 1) * 64], 6) as usize;
        if slot < 4 {
            return slot as u32;
        }
        let footer_bits = ((slot >> 1) - 1) as u32;
        let base = ((2 | (slot & 1)) << (footer_bits as usize)) as u32;
        if slot < 14 {
            base + rc.decode_bit_tree_reverse(&mut self.pos_special, (base as usize) - slot, footer_bits)
        } else {
            let hi = rc.decode_direct_bits(footer_bits - 4) << 4;
            let lo = rc.decode_bit_tree_reverse(&mut self.pos_align, 0, 4);
            base + hi + lo
        }
    }

    fn price_rep_prefix(&self, state: usize, pos_state: usize, rep_idx: usize) -> u32 {
        let p = bit_price(self.is_match[state * 16 + pos_state], 1) + bit_price(self.is_rep[state], 1);
        if rep_idx == 0 {
            p + bit_price(self.is_rep_g0[state], 0) + bit_price(self.is_rep0_long[state * 16 + pos_state], 1)
        } else if rep_idx == 1 {
            p + bit_price(self.is_rep_g0[state], 1) + bit_price(self.is_rep_g1[state], 0)
        } else if rep_idx == 2 {
            p + bit_price(self.is_rep_g0[state], 1) + bit_price(self.is_rep_g1[state], 1) + bit_price(self.is_rep_g2[state], 0)
        } else {
            p + bit_price(self.is_rep_g0[state], 1) + bit_price(self.is_rep_g1[state], 1) + bit_price(self.is_rep_g2[state], 1)
        }
    }
}

// ---------------------------------------------------------------------------
// Hash-Chain Match Finder (2/3/4-byte hashes, up to 16 MiB window)
// ---------------------------------------------------------------------------

const HASH2_SIZE: usize = 1 << 16;
const HASH3_BITS: usize = 16;
const HASH3_SIZE: usize = 1 << HASH3_BITS;
const HASH4_BITS: usize = 20;
const HASH4_SIZE: usize = 1 << HASH4_BITS;
const NIL: u32 = u32::MAX;

fn hash2(input: &[u8], pos: usize) -> usize {
    (input[pos] as usize) | ((input[pos + 1] as usize) << 8)
}

fn hash3(input: &[u8], pos: usize) -> usize {
    let v = (input[pos] as u32) | ((input[pos + 1] as u32) << 8) | ((input[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH3_BITS)) as usize
}

fn hash4(input: &[u8], pos: usize) -> usize {
    let v = (input[pos] as u32)
        | ((input[pos + 1] as u32) << 8)
        | ((input[pos + 2] as u32) << 16)
        | ((input[pos + 3] as u32) << 24);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH4_BITS)) as usize
}

fn match_len_at(input: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    let mut n = 0usize;
    while n < max_len && input[a + n] == input[b + n] {
        n += 1;
    }
    n
}

struct MatchFinder {
    dict_size: usize,
    dict_mask: usize,
    head2: Vec<u32>,
    head3: Vec<u32>,
    head4: Vec<u32>,
    prev: Vec<u32>,
    max_chain: usize,
    next_pos: usize,
}

impl MatchFinder {
    fn new(dict_size: usize, max_chain: usize) -> MatchFinder {
        let mut ds = 1usize << 16;
        while ds < dict_size && ds < (1usize << 24) {
            ds <<= 1;
        }
        MatchFinder {
            dict_size: ds,
            dict_mask: ds - 1,
            head2: vec![NIL; HASH2_SIZE],
            head3: vec![NIL; HASH3_SIZE],
            head4: vec![NIL; HASH4_SIZE],
            prev: vec![NIL; ds],
            max_chain,
            next_pos: 0,
        }
    }

    fn insert_one(&mut self, input: &[u8], pos: usize) -> (u32, u32, u32) {
        let mut prev2 = NIL;
        let mut prev3 = NIL;
        let mut prev4 = NIL;
        if pos + 2 <= input.len() {
            let h2 = hash2(input, pos);
            prev2 = self.head2[h2];
            self.head2[h2] = pos as u32;
        }
        if pos + 3 <= input.len() {
            let h3 = hash3(input, pos);
            prev3 = self.head3[h3];
            self.head3[h3] = pos as u32;
        }
        if pos + 4 <= input.len() {
            let h4 = hash4(input, pos);
            prev4 = self.head4[h4];
            self.head4[h4] = pos as u32;
            self.prev[pos & self.dict_mask] = prev4;
        } else {
            self.prev[pos & self.dict_mask] = NIL;
        }
        self.next_pos = pos + 1;
        (prev2, prev3, prev4)
    }

    fn advance_to(&mut self, input: &[u8], target_pos: usize) {
        while self.next_pos < target_pos {
            let p = self.next_pos;
            self.insert_one(input, p);
        }
    }

    /// Inserts `pos` (advancing `next_pos` if needed) and collects best `(len, dist_m1)` pairs
    /// with strictly increasing lengths.
    fn find_matches(&mut self, input: &[u8], pos: usize, out: &mut Vec<(usize, u32)>) {
        out.clear();
        self.advance_to(input, pos);
        let (prev2, prev3, mut cur) = self.insert_one(input, pos);
        let rem = input.len() - pos;
        if rem < 2 {
            return;
        }
        let max_len = if rem < K_MAX_MATCH { rem } else { K_MAX_MATCH };
        let min_pos = if pos > self.dict_size { pos - self.dict_size } else { 0 };
        let mut best_len = 1usize;

        if prev2 != NIL {
            let p2 = prev2 as usize;
            if p2 >= min_pos && p2 < pos && (pos - p2) <= 4096 {
                let l = 2 + match_len_at(input, p2 + 2, pos + 2, max_len - 2);
                best_len = l;
                out.push((l, (pos - p2 - 1) as u32));
                if l == max_len {
                    return;
                }
            }
        }

        if rem < 3 {
            return;
        }

        if prev3 != NIL {
            let p3 = prev3 as usize;
            if p3 >= min_pos
                && p3 < pos
                && input[p3] == input[pos]
                && input[p3 + 1] == input[pos + 1]
                && input[p3 + 2] == input[pos + 2]
            {
                let l = 3 + match_len_at(input, p3 + 3, pos + 3, max_len - 3);
                if l > best_len {
                    best_len = l;
                    out.push((l, (pos - p3 - 1) as u32));
                    if l == max_len {
                        return;
                    }
                }
            }
        }

        if rem < 4 {
            return;
        }
        let mut steps = 0usize;
        while cur != NIL && steps < self.max_chain {
            let cand = cur as usize;
            if cand < min_pos || cand >= pos {
                break;
            }
            if input[cand + best_len] == input[pos + best_len]
                && input[cand] == input[pos]
                && input[cand + 1] == input[pos + 1]
                && input[cand + 2] == input[pos + 2]
                && input[cand + 3] == input[pos + 3]
            {
                let l = 4 + match_len_at(input, cand + 4, pos + 4, max_len - 4);
                if l > best_len {
                    best_len = l;
                    out.push((l, (pos - cand - 1) as u32));
                    if l == max_len {
                        break;
                    }
                }
            }
            let next = self.prev[cand & self.dict_mask];
            if next >= cur {
                break;
            }
            cur = next;
            steps += 1;
        }
    }
}

#[derive(Clone, Copy)]
enum Choice {
    Literal,
    ShortRep0,
    Rep(usize, usize), // (rep_idx, len)
    Match(usize, u32), // (len, dist_m1)
}

fn rotate_reps(reps: [u32; 4], rep_idx: usize) -> [u32; 4] {
    if rep_idx == 0 {
        reps
    } else if rep_idx == 1 {
        [reps[1], reps[0], reps[2], reps[3]]
    } else if rep_idx == 2 {
        [reps[2], reps[0], reps[1], reps[3]]
    } else {
        [reps[3], reps[0], reps[1], reps[2]]
    }
}

fn emit_choice(
    rc: &mut RangeEncoder,
    model: &mut LzmaModel,
    input: &[u8],
    pos: usize,
    state: &mut usize,
    reps: &mut [u32; 4],
    choice: Choice,
) -> usize {
    let pos_state = pos & model.pb_mask;
    let st = *state;
    match choice {
        Choice::Literal => {
            rc.encode_bit(&mut model.is_match[st * 16 + pos_state], 0);
            let prev_byte = if pos > 0 { input[pos - 1] } else { 0 };
            let match_byte = if pos > (reps[0] as usize) {
                input[pos - (reps[0] as usize) - 1]
            } else {
                0
            };
            model.encode_literal(rc, pos, prev_byte, st, input[pos], match_byte);
            *state = state_update_char(st);
            1
        }
        Choice::ShortRep0 => {
            rc.encode_bit(&mut model.is_match[st * 16 + pos_state], 1);
            rc.encode_bit(&mut model.is_rep[st], 1);
            rc.encode_bit(&mut model.is_rep_g0[st], 0);
            rc.encode_bit(&mut model.is_rep0_long[st * 16 + pos_state], 0);
            *state = state_update_short_rep(st);
            1
        }
        Choice::Rep(rep_idx, len) => {
            rc.encode_bit(&mut model.is_match[st * 16 + pos_state], 1);
            rc.encode_bit(&mut model.is_rep[st], 1);
            if rep_idx == 0 {
                rc.encode_bit(&mut model.is_rep_g0[st], 0);
                rc.encode_bit(&mut model.is_rep0_long[st * 16 + pos_state], 1);
            } else {
                rc.encode_bit(&mut model.is_rep_g0[st], 1);
                if rep_idx == 1 {
                    rc.encode_bit(&mut model.is_rep_g1[st], 0);
                } else {
                    rc.encode_bit(&mut model.is_rep_g1[st], 1);
                    if rep_idx == 2 {
                        rc.encode_bit(&mut model.is_rep_g2[st], 0);
                    } else {
                        rc.encode_bit(&mut model.is_rep_g2[st], 1);
                    }
                }
                *reps = rotate_reps(*reps, rep_idx);
            }
            model.rep_len.encode(rc, len - 2, pos_state);
            *state = state_update_rep(st);
            len
        }
        Choice::Match(len, dist_m1) => {
            rc.encode_bit(&mut model.is_match[st * 16 + pos_state], 1);
            rc.encode_bit(&mut model.is_rep[st], 0);
            model.match_len.encode(rc, len - 2, pos_state);
            model.encode_dist(rc, dist_m1, len - 2);
            *reps = [dist_m1, reps[0], reps[1], reps[2]];
            *state = state_update_match(st);
            len
        }
    }
}

fn best_choice_at(
    model: &LzmaModel,
    input: &[u8],
    pos: usize,
    state: usize,
    reps: &[u32; 4],
    matches: &[(usize, u32)],
) -> (Choice, u32, usize) {
    let pos_state = pos & model.pb_mask;
    let prev_byte = if pos > 0 { input[pos - 1] } else { 0 };
    let match_byte = if pos > (reps[0] as usize) {
        input[pos - (reps[0] as usize) - 1]
    } else {
        0
    };
    let rem = input.len() - pos;
    let max_len = if rem < K_MAX_MATCH { rem } else { K_MAX_MATCH };

    let lit_price = bit_price(model.is_match[state * 16 + pos_state], 0)
        + model.price_literal(pos, prev_byte, state, input[pos], match_byte);
    let mut best_choice = Choice::Literal;
    let mut best_price = lit_price;
    let mut best_len = 1usize;

    let is_better = |cand_price: u32, cand_len: usize, cur_price: u32, cur_len: usize| -> bool {
        (cand_price as u64) * (cur_len as u64) < (cur_price as u64) * (cand_len as u64)
    };

    let mut r_idx = 0usize;
    while r_idx < 4 {
        let d = reps[r_idx] as usize;
        if pos > d && input[pos - d - 1] == input[pos] {
            let l = 1 + match_len_at(input, pos - d, pos + 1, max_len - 1);
            if r_idx == 0 && l == 1 {
                let p = bit_price(model.is_match[state * 16 + pos_state], 1)
                    + bit_price(model.is_rep[state], 1)
                    + bit_price(model.is_rep_g0[state], 0)
                    + bit_price(model.is_rep0_long[state * 16 + pos_state], 0);
                if p < best_price {
                    best_choice = Choice::ShortRep0;
                    best_price = p;
                    best_len = 1;
                }
            }
            if l >= K_MIN_MATCH {
                let p = model.price_rep_prefix(state, pos_state, r_idx) + model.rep_len.price(l - 2, pos_state);
                if is_better(p, l, best_price, best_len) {
                    best_choice = Choice::Rep(r_idx, l);
                    best_price = p;
                    best_len = l;
                }
            }
        }
        r_idx += 1;
    }

    let match_prefix = bit_price(model.is_match[state * 16 + pos_state], 1) + bit_price(model.is_rep[state], 0);
    for &(l, dist_m1) in matches.iter() {
        if l < K_MIN_MATCH {
            continue;
        }
        let p = match_prefix + model.match_len.price(l - 2, pos_state) + model.price_dist(dist_m1, l - 2);
        if is_better(p, l, best_price, best_len) {
            best_choice = Choice::Match(l, dist_m1);
            best_price = p;
            best_len = l;
        }
    }

    (best_choice, best_price, best_len)
}

#[derive(Clone, Copy)]
struct OptNode {
    price: u32,
    state: usize,
    reps: [u32; 4],
    prev_idx: u16,
    choice: Choice,
}

impl OptNode {
    fn empty() -> OptNode {
        OptNode {
            price: u32::MAX,
            state: 0,
            reps: [0, 0, 0, 0],
            prev_idx: 0,
            choice: Choice::Literal,
        }
    }
}

fn relax(
    opt: &mut [OptNode],
    idx: usize,
    price: u32,
    state: usize,
    reps: [u32; 4],
    prev_idx: usize,
    choice: Choice,
    len_end: &mut usize,
) {
    if price < opt[idx].price {
        opt[idx].price = price;
        opt[idx].state = state;
        opt[idx].reps = reps;
        opt[idx].prev_idx = prev_idx as u16;
        opt[idx].choice = choice;
        if idx > *len_end {
            *len_end = idx;
        }
    }
}

/// Forward dynamic-programming optimal parser (standard LZMA Optimum block search).
fn encode_optimal(
    rc: &mut RangeEncoder,
    model: &mut LzmaModel,
    mf: &mut MatchFinder,
    input: &[u8],
    opt_limit: usize,
    nice_len: usize,
) {
    let buf_size = opt_limit + K_MAX_MATCH + 4;
    let mut opt: Vec<OptNode> = vec![OptNode::empty(); buf_size];
    let mut matches: Vec<(usize, u32)> = Vec::with_capacity(64);
    let mut path: Vec<Choice> = Vec::with_capacity(opt_limit + 4);

    let mut state: usize = 0;
    let mut reps: [u32; 4] = [0, 0, 0, 0];
    let mut pos: usize = 0;

    while pos < input.len() {
        mf.find_matches(input, pos, &mut matches);
        let rem0 = input.len() - pos;
        let max_len0 = if rem0 < K_MAX_MATCH { rem0 } else { K_MAX_MATCH };

        // Fast path: if a rep or match reaches nice_len right at pos, take the best one immediately
        let mut best_rep_idx = 0usize;
        let mut best_rep_len = 0usize;
        let mut r_idx = 0usize;
        while r_idx < 4 {
            let d = reps[r_idx] as usize;
            if pos > d && input[pos - d - 1] == input[pos] {
                let l = 1 + match_len_at(input, pos - d, pos + 1, max_len0 - 1);
                if l > best_rep_len {
                    best_rep_len = l;
                    best_rep_idx = r_idx;
                }
            }
            r_idx += 1;
        }
        let max_match_len = if let Some(&(l, _)) = matches.last() { l } else { 0 };
        if best_rep_len >= nice_len && best_rep_len >= max_match_len {
            let adv = emit_choice(rc, model, input, pos, &mut state, &mut reps, Choice::Rep(best_rep_idx, best_rep_len));
            pos += adv;
            continue;
        }
        if max_match_len >= nice_len {
            let &(l, d) = matches.last().unwrap();
            let adv = emit_choice(rc, model, input, pos, &mut state, &mut reps, Choice::Match(l, d));
            pos += adv;
            continue;
        }

        // Initialize DP root at cur = 0
        opt[0] = OptNode {
            price: 0,
            state,
            reps,
            prev_idx: 0,
            choice: Choice::Literal,
        };
        let mut len_end: usize = 0;
        let mut cleared_up_to: usize = 0;

        let ensure_clear = |opt: &mut [OptNode], cleared: &mut usize, target: usize| {
            while *cleared < target {
                *cleared += 1;
                opt[*cleared].price = u32::MAX;
            }
        };

        let mut cur: usize = 0;
        let target_idx: usize;

        loop {
            if cur > 0 {
                if cur >= len_end || cur >= opt_limit {
                    target_idx = if cur >= len_end {
                        len_end
                    } else {
                        // Pick reachable node in cur..=len_end with lowest price per byte
                        let mut best_t = cur;
                        let mut best_p = opt[cur].price;
                        let mut k = cur + 1;
                        while k <= len_end {
                            let pk = opt[k].price;
                            if pk < u32::MAX
                                && (best_p == u32::MAX
                                    || (pk as u64) * (best_t as u64) < (best_p as u64) * (k as u64))
                            {
                                best_t = k;
                                best_p = pk;
                            }
                            k += 1;
                        }
                        best_t
                    };
                    break;
                }
                if pos + cur >= input.len() {
                    target_idx = cur;
                    break;
                }
                if opt[cur].price == u32::MAX {
                    cur += 1;
                    continue;
                }
                mf.find_matches(input, pos + cur, &mut matches);
            }

            let cur_pos = pos + cur;
            let cur_price = opt[cur].price;
            let cur_state = opt[cur].state;
            let cur_reps = opt[cur].reps;
            let pos_state = cur_pos & model.pb_mask;
            let prev_byte = if cur_pos > 0 { input[cur_pos - 1] } else { 0 };
            let match_byte = if cur_pos > (cur_reps[0] as usize) {
                input[cur_pos - (cur_reps[0] as usize) - 1]
            } else {
                0
            };
            let rem = input.len() - cur_pos;
            let max_len = if rem < K_MAX_MATCH { rem } else { K_MAX_MATCH };

            // 1. Literal -> cur + 1
            ensure_clear(&mut opt, &mut cleared_up_to, cur + 1);
            let lit_p = cur_price
                + bit_price(model.is_match[cur_state * 16 + pos_state], 0)
                + model.price_literal(cur_pos, prev_byte, cur_state, input[cur_pos], match_byte);
            relax(
                &mut opt,
                cur + 1,
                lit_p,
                state_update_char(cur_state),
                cur_reps,
                cur,
                Choice::Literal,
                &mut len_end,
            );

            // 2. Reps (ShortRep0 + Rep(0..4))
            let mut hit_nice: Option<usize> = None;
            let mut ri = 0usize;
            while ri < 4 {
                let d = cur_reps[ri] as usize;
                if cur_pos > d && input[cur_pos - d - 1] == input[cur_pos] {
                    let rl = 1 + match_len_at(input, cur_pos - d, cur_pos + 1, max_len - 1);
                    if ri == 0 {
                        let sr_p = cur_price
                            + bit_price(model.is_match[cur_state * 16 + pos_state], 1)
                            + bit_price(model.is_rep[cur_state], 1)
                            + bit_price(model.is_rep_g0[cur_state], 0)
                            + bit_price(model.is_rep0_long[cur_state * 16 + pos_state], 0);
                        relax(
                            &mut opt,
                            cur + 1,
                            sr_p,
                            state_update_short_rep(cur_state),
                            cur_reps,
                            cur,
                            Choice::ShortRep0,
                            &mut len_end,
                        );
                    }
                    if rl >= K_MIN_MATCH {
                        ensure_clear(&mut opt, &mut cleared_up_to, cur + rl);
                        let rep_prefix = cur_price + model.price_rep_prefix(cur_state, pos_state, ri);
                        let next_st = state_update_rep(cur_state);
                        let next_reps = rotate_reps(cur_reps, ri);
                        let mut l = K_MIN_MATCH;
                        while l <= rl {
                            let p = rep_prefix + model.rep_len.price(l - 2, pos_state);
                            relax(
                                &mut opt,
                                cur + l,
                                p,
                                next_st,
                                next_reps,
                                cur,
                                Choice::Rep(ri, l),
                                &mut len_end,
                            );
                            l += 1;
                        }
                        if rl >= nice_len {
                            hit_nice = Some(cur + rl);
                        }
                    }
                }
                ri += 1;
            }

            // 3. Normal LZ matches (relax all lengths covered by increasing match candidates)
            if !matches.is_empty() {
                let last_ml = matches[matches.len() - 1].0;
                ensure_clear(&mut opt, &mut cleared_up_to, cur + last_ml);
                let match_prefix = cur_price
                    + bit_price(model.is_match[cur_state * 16 + pos_state], 1)
                    + bit_price(model.is_rep[cur_state], 0);
                let next_st = state_update_match(cur_state);
                let mut l = K_MIN_MATCH;
                for &(ml, dist_m1) in matches.iter() {
                    if ml < l {
                        continue;
                    }
                    let next_reps = [dist_m1, cur_reps[0], cur_reps[1], cur_reps[2]];
                    while l <= ml {
                        let p = match_prefix
                            + model.match_len.price(l - 2, pos_state)
                            + model.price_dist(dist_m1, l - 2);
                        relax(
                            &mut opt,
                            cur + l,
                            p,
                            next_st,
                            next_reps,
                            cur,
                            Choice::Match(l, dist_m1),
                            &mut len_end,
                        );
                        l += 1;
                    }
                }
                if last_ml >= nice_len {
                    let cand = cur + last_ml;
                    match hit_nice {
                        Some(prev_t) if prev_t >= cand => {}
                        _ => hit_nice = Some(cand),
                    }
                }
            }

            if let Some(t) = hit_nice {
                target_idx = t;
                break;
            }

            // Early exit when only a single byte is reachable (no match at cur=0)
            if cur == 0 && len_end == 1 {
                target_idx = 1;
                break;
            }

            cur += 1;
        }

        // Backtrack optimal choice sequence from target_idx -> 0
        path.clear();
        let mut back = target_idx;
        while back > 0 {
            let node = opt[back];
            path.push(node.choice);
            back = node.prev_idx as usize;
        }

        // Emit choices in forward order
        let mut i = path.len();
        while i > 0 {
            i -= 1;
            let adv = emit_choice(rc, model, input, pos, &mut state, &mut reps, path[i]);
            pos += adv;
        }
    }
}

/// Compresses `input` into a standard `.lzma` (FORMAT_ALONE) stream interoperable
/// with `xz --format=lzma` and `lzma`. `level` is clamped to `1..=9` (default `6`).
pub fn compress(input: &[u8], level: u8) -> Vec<u8> {
    let lvl = if level < 1 { 1 } else if level > 9 { 9 } else { level };
    // (dict_size, max_chain, mode: 0=greedy, 1=lazy, 2=optimal, opt_limit, nice_len)
    let (dict_size, max_chain, mode, opt_limit, nice_len): (usize, usize, u8, usize, usize) = match lvl {
        1 => (1 << 18, 8, 0, 0, 32),
        2 => (1 << 19, 16, 0, 0, 48),
        3 => (1 << 20, 24, 1, 0, 64),
        4 => (1 << 21, 32, 1, 0, 96),
        5 => (1 << 22, 48, 1, 0, 128),
        6 => (1 << 23, 64, 2, 256, 128),
        7 => (1 << 23, 96, 2, 256, 192),
        8 => (1 << 24, 128, 2, 512, 256),
        _ => (1 << 24, 192, 2, 512, 273),
    };
    let effective_dict = if input.len() < (1 << 16) {
        1 << 16
    } else if input.len() < dict_size {
        let mut d = 1 << 16;
        while d < input.len() && d < dict_size {
            d <<= 1;
        }
        d
    } else {
        dict_size
    };

    let mut out = Vec::with_capacity(13 + input.len() / 2 + 64);
    out.push(K_PROPS_DEFAULT);
    out.extend_from_slice(&(effective_dict as u32).to_le_bytes());
    out.extend_from_slice(&(input.len() as u64).to_le_bytes());

    let mut rc = RangeEncoder::new(input.len() / 2 + 64);
    let mut model = LzmaModel::new(K_DEFAULT_LC, K_DEFAULT_LP, K_DEFAULT_PB);
    let mut mf = MatchFinder::new(effective_dict, max_chain);

    if mode == 2 {
        encode_optimal(&mut rc, &mut model, &mut mf, input, opt_limit, nice_len);
    } else {
        let use_lazy = mode == 1;
        let mut state: usize = 0;
        let mut reps: [u32; 4] = [0, 0, 0, 0];
        let mut pos: usize = 0;
        let mut cur_matches: Vec<(usize, u32)> = Vec::with_capacity(32);
        let mut next_matches: Vec<(usize, u32)> = Vec::with_capacity(32);
        let mut has_next = false;

        while pos < input.len() {
            if has_next {
                std::mem::swap(&mut cur_matches, &mut next_matches);
                has_next = false;
            } else {
                mf.find_matches(input, pos, &mut cur_matches);
            }

            let (mut choice, cur_price, cur_len) = best_choice_at(&model, input, pos, state, &reps, &cur_matches);

            if use_lazy && cur_len >= 2 && cur_len < nice_len && pos + 1 < input.len() {
                mf.find_matches(input, pos + 1, &mut next_matches);
                has_next = true;
                let next_state = state_update_char(state);
                let (_, next_price, next_len) =
                    best_choice_at(&model, input, pos + 1, next_state, &reps, &next_matches);
                if next_len > cur_len {
                    let pos_state = pos & model.pb_mask;
                    let prev_byte = if pos > 0 { input[pos - 1] } else { 0 };
                    let match_byte = if pos > (reps[0] as usize) {
                        input[pos - (reps[0] as usize) - 1]
                    } else {
                        0
                    };
                    let lit_p = bit_price(model.is_match[state * 16 + pos_state], 0)
                        + model.price_literal(pos, prev_byte, state, input[pos], match_byte);
                    if ((lit_p + next_price) as u64) * (cur_len as u64)
                        < (cur_price as u64) * ((1 + next_len) as u64)
                    {
                        choice = Choice::Literal;
                    }
                }
            }

            let adv = emit_choice(&mut rc, &mut model, input, pos, &mut state, &mut reps, choice);
            if adv > 1 {
                has_next = false;
            }
            pos += adv;
        }
    }

    rc.finish();
    out.extend_from_slice(&rc.out);
    out
}

/// Decodes a standard `.lzma` (FORMAT_ALONE) stream (including files produced by `xz --format=lzma`).
/// Returns `Err` on malformed headers, out-of-bounds backreferences, or truncated streams.
pub fn decompress(stream: &[u8]) -> Result<Vec<u8>, String> {
    if stream.len() < 18 {
        return Err(String::from("lzma stream too short"));
    }
    let props = stream[0];
    if props >= 225 {
        return Err(String::from("invalid lzma properties byte"));
    }
    let lc = props % 9;
    let rem = props / 9;
    let lp = rem % 5;
    let pb = rem / 5;
    if lc + lp > 8 {
        return Err(String::from("unsupported lc+lp > 8"));
    }
    let dict_size = u32::from_le_bytes([stream[1], stream[2], stream[3], stream[4]]);
    let orig_len = u64::from_le_bytes([
        stream[5], stream[6], stream[7], stream[8],
        stream[9], stream[10], stream[11], stream[12],
    ]);
    let unknown_size = orig_len == u64::MAX;
    if !unknown_size && orig_len > 512 * 1024 * 1024 {
        return Err(String::from("uncompressed size exceeds 512 MiB safety cap"));
    }
    let _ = dict_size;

    let mut rc = match RangeDecoder::new(&stream[13..]) {
        Some(r) => r,
        None => return Err(String::from("invalid lzma range decoder header")),
    };
    let mut model = LzmaModel::new(lc, lp, pb);
    let mut out: Vec<u8> = if unknown_size {
        Vec::with_capacity(stream.len() * 4)
    } else {
        Vec::with_capacity(orig_len as usize)
    };

    let mut state: usize = 0;
    let mut reps: [u32; 4] = [0, 0, 0, 0];

    while unknown_size || (out.len() as u64) < orig_len {
        if rc.eof_overread > 8 {
            return Err(String::from("corrupt lzma: truncated stream"));
        }
        if out.len() > 512 * 1024 * 1024 {
            return Err(String::from("corrupt lzma: output exceeds 512 MiB cap"));
        }
        let pos = out.len();
        let pos_state = pos & model.pb_mask;
        if rc.decode_bit(&mut model.is_match[state * 16 + pos_state]) == 0 {
            let prev_byte = if pos > 0 { out[pos - 1] } else { 0 };
            let match_byte = if pos > (reps[0] as usize) {
                out[pos - (reps[0] as usize) - 1]
            } else {
                0
            };
            let b = model.decode_literal(&mut rc, pos, prev_byte, state, match_byte);
            out.push(b);
            state = state_update_char(state);
        } else {
            let len: usize;
            if rc.decode_bit(&mut model.is_rep[state]) == 1 {
                if rc.decode_bit(&mut model.is_rep_g0[state]) == 0 {
                    if rc.decode_bit(&mut model.is_rep0_long[state * 16 + pos_state]) == 0 {
                        let d = reps[0] as usize;
                        if d >= pos {
                            return Err(String::from("corrupt lzma: short rep0 out of range"));
                        }
                        out.push(out[pos - d - 1]);
                        state = state_update_short_rep(state);
                        continue;
                    }
                } else {
                    let dist = if rc.decode_bit(&mut model.is_rep_g1[state]) == 0 {
                        reps[1]
                    } else if rc.decode_bit(&mut model.is_rep_g2[state]) == 0 {
                        let d = reps[2];
                        reps[2] = reps[1];
                        d
                    } else {
                        let d = reps[3];
                        reps[3] = reps[2];
                        reps[2] = reps[1];
                        d
                    };
                    reps[1] = reps[0];
                    reps[0] = dist;
                }
                len = model.rep_len.decode(&mut rc, pos_state) + 2;
                state = state_update_rep(state);
            } else {
                reps[3] = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                let len_m2 = model.match_len.decode(&mut rc, pos_state);
                len = len_m2 + 2;
                state = state_update_match(state);
                let dist = model.decode_dist(&mut rc, len_m2);
                if dist == u32::MAX {
                    // Standard LZMA end-of-payload marker
                    break;
                }
                reps[0] = dist;
            }
            let d = reps[0] as usize;
            if d >= out.len() {
                return Err(String::from("corrupt lzma: match distance exceeds output length"));
            }
            if !unknown_size && (out.len() + len) as u64 > orig_len {
                return Err(String::from("corrupt lzma: match overflows declared size"));
            }
            let mut i = 0usize;
            while i < len {
                let b = out[out.len() - d - 1];
                out.push(b);
                i += 1;
            }
        }
    }

    if rc.eof_overread > 8 {
        return Err(String::from("corrupt lzma: truncated stream"));
    }
    Ok(out)
}
