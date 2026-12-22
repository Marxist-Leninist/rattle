//! Mode 1 (`LZRC`): Large-window (4 MiB) LZ77 + 4-entry repeat-offset cache +
//! 12-state LZMA-style adaptive binary Range Coder with matched-literal context modeling.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero floats, zero external dependencies,
//! bit-exact wire-compatible with the native Rattle `.rt` implementation.

#![forbid(unsafe_code)]

use rcmp_core::{Error, PROB_HALF, RangeDecoder, RangeEncoder};

const NUM_STATES: usize = 12;
const POS_STATES: usize = 4;
const POS_MASK: usize = POS_STATES - 1;
const LC: u32 = 3;
const LIT_STATES: usize = 1 << LC; // 8

const WINDOW_BITS: usize = 22; // 4 MiB window
const WINDOW_SIZE: usize = 1 << WINDOW_BITS;
const HASH4_BITS: usize = 18;
const HASH4_SIZE: usize = 1 << HASH4_BITS;
const HASH4_MASK: usize = HASH4_SIZE - 1;
const HASH3_BITS: usize = 16;
const HASH3_SIZE: usize = 1 << HASH3_BITS;
const HASH3_MASK: usize = HASH3_SIZE - 1;
const MAX_MATCH: usize = 273;
const MIN_MATCH: usize = 2;
const MAX_CHAIN: usize = 48;
const ADAPT_SHIFT: u32 = 5;

const NUM_DIST_SLOTS: usize = 64;
const END_POS_MODEL_INDEX: usize = 14;
const NUM_FULL_DISTANCES: usize = 1 << (END_POS_MODEL_INDEX / 2); // 128

#[inline(always)]
fn state_after_lit(s: usize) -> usize {
    if s < 4 {
        0
    } else if s < 10 {
        s - 3
    } else {
        s - 6
    }
}

#[inline(always)]
fn state_after_match(s: usize) -> usize {
    if s < 7 { 7 } else { 10 }
}

#[inline(always)]
fn state_after_rep(s: usize) -> usize {
    if s < 7 { 8 } else { 11 }
}

#[inline(always)]
fn state_after_short_rep(s: usize) -> usize {
    if s < 7 { 9 } else { 11 }
}

#[inline(always)]
fn len_to_dist_state(len: usize) -> usize {
    let l = len.saturating_sub(2);
    if l < 4 { l } else { 3 }
}

#[inline(always)]
fn dist_to_slot(dist_m1: u32) -> u32 {
    if dist_m1 < 4 {
        return dist_m1;
    }
    let msb = 31 - dist_m1.leading_zeros();
    let second = (dist_m1 >> (msb - 1)) & 1;
    (msb << 1) + second
}

struct LenModel {
    choice0: u16,
    choice1: u16,
    low: [[u16; 8]; POS_STATES],
    mid: [[u16; 8]; POS_STATES],
    high: [u16; 256],
}

impl LenModel {
    fn new() -> Self {
        Self {
            choice0: PROB_HALF,
            choice1: PROB_HALF,
            low: [[PROB_HALF; 8]; POS_STATES],
            mid: [[PROB_HALF; 8]; POS_STATES],
            high: [PROB_HALF; 256],
        }
    }

    fn encode(&mut self, enc: &mut RangeEncoder, len: usize, pos_state: usize) {
        let l = (len - MIN_MATCH) as u32;
        if l < 8 {
            enc.encode_bit_adapt(&mut self.choice0, 0, ADAPT_SHIFT);
            enc.encode_bit_tree(&mut self.low[pos_state], 3, l, ADAPT_SHIFT);
        } else if l < 16 {
            enc.encode_bit_adapt(&mut self.choice0, 1, ADAPT_SHIFT);
            enc.encode_bit_adapt(&mut self.choice1, 0, ADAPT_SHIFT);
            enc.encode_bit_tree(&mut self.mid[pos_state], 3, l - 8, ADAPT_SHIFT);
        } else {
            enc.encode_bit_adapt(&mut self.choice0, 1, ADAPT_SHIFT);
            enc.encode_bit_adapt(&mut self.choice1, 1, ADAPT_SHIFT);
            enc.encode_bit_tree(&mut self.high, 8, l - 16, ADAPT_SHIFT);
        }
    }

    fn decode(&mut self, dec: &mut RangeDecoder<'_>, pos_state: usize) -> usize {
        if dec.decode_bit_adapt(&mut self.choice0, ADAPT_SHIFT) == 0 {
            dec.decode_bit_tree(&mut self.low[pos_state], 3, ADAPT_SHIFT) as usize + MIN_MATCH
        } else if dec.decode_bit_adapt(&mut self.choice1, ADAPT_SHIFT) == 0 {
            dec.decode_bit_tree(&mut self.mid[pos_state], 3, ADAPT_SHIFT) as usize + 8 + MIN_MATCH
        } else {
            dec.decode_bit_tree(&mut self.high, 8, ADAPT_SHIFT) as usize + 16 + MIN_MATCH
        }
    }
}

struct Model {
    is_match: [[u16; POS_STATES]; NUM_STATES],
    is_rep: [u16; NUM_STATES],
    is_rep0: [u16; NUM_STATES],
    is_rep0_long: [[u16; POS_STATES]; NUM_STATES],
    is_rep1: [u16; NUM_STATES],
    is_rep2: [u16; NUM_STATES],
    lit_probs: Vec<u16>, // LIT_STATES * 0x300
    match_len: LenModel,
    rep_len: LenModel,
    dist_slot: [[u16; NUM_DIST_SLOTS]; 4],
    spec_pos: [u16; NUM_FULL_DISTANCES],
    align: [u16; 16],
}

impl Model {
    fn new() -> Self {
        Self {
            is_match: [[PROB_HALF; POS_STATES]; NUM_STATES],
            is_rep: [PROB_HALF; NUM_STATES],
            is_rep0: [PROB_HALF; NUM_STATES],
            is_rep0_long: [[PROB_HALF; POS_STATES]; NUM_STATES],
            is_rep1: [PROB_HALF; NUM_STATES],
            is_rep2: [PROB_HALF; NUM_STATES],
            lit_probs: vec![PROB_HALF; LIT_STATES * 0x300],
            match_len: LenModel::new(),
            rep_len: LenModel::new(),
            dist_slot: [[PROB_HALF; NUM_DIST_SLOTS]; 4],
            spec_pos: [PROB_HALF; NUM_FULL_DISTANCES],
            align: [PROB_HALF; 16],
        }
    }

    fn encode_lit(&mut self, enc: &mut RangeEncoder, prev: u8, byte: u8, matched: bool, match_byte: u8) {
        let base = ((prev >> (8 - LC)) as usize) * 0x300;
        let mut sym = (byte as usize) | 0x100;
        if matched {
            let mut mb = match_byte as usize;
            while sym < 0x10000 {
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let bit = ((sym >> 7) & 1) as u32;
                let idx = base + ((1 + mbit) << 8) + (sym >> 8);
                enc.encode_bit_adapt(&mut self.lit_probs[idx], bit, ADAPT_SHIFT);
                sym = (sym << 1) | (bit as usize);
                if mbit != (bit as usize) {
                    while sym < 0x10000 {
                        let b = ((sym >> 7) & 1) as u32;
                        let i2 = base + (sym >> 8);
                        enc.encode_bit_adapt(&mut self.lit_probs[i2], b, ADAPT_SHIFT);
                        sym = (sym << 1) | (b as usize);
                    }
                    break;
                }
            }
        } else {
            while sym < 0x10000 {
                let bit = ((sym >> 7) & 1) as u32;
                let idx = base + (sym >> 8);
                enc.encode_bit_adapt(&mut self.lit_probs[idx], bit, ADAPT_SHIFT);
                sym = (sym << 1) | (bit as usize);
            }
        }
    }

    fn decode_lit(&mut self, dec: &mut RangeDecoder<'_>, prev: u8, matched: bool, match_byte: u8) -> u8 {
        let base = ((prev >> (8 - LC)) as usize) * 0x300;
        let mut sym = 1usize;
        if matched {
            let mut mb = match_byte as usize;
            while sym < 0x100 {
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let idx = base + ((1 + mbit) << 8) + sym;
                let bit = dec.decode_bit_adapt(&mut self.lit_probs[idx], ADAPT_SHIFT) as usize;
                sym = (sym << 1) | bit;
                if mbit != bit {
                    while sym < 0x100 {
                        let b = dec.decode_bit_adapt(&mut self.lit_probs[base + sym], ADAPT_SHIFT) as usize;
                        sym = (sym << 1) | b;
                    }
                    break;
                }
            }
        } else {
            while sym < 0x100 {
                let bit = dec.decode_bit_adapt(&mut self.lit_probs[base + sym], ADAPT_SHIFT) as usize;
                sym = (sym << 1) | bit;
            }
        }
        (sym & 0xFF) as u8
    }

    fn encode_dist(&mut self, enc: &mut RangeEncoder, dist: usize, len: usize) {
        let d = (dist - 1) as u32;
        let slot = dist_to_slot(d);
        let dstate = len_to_dist_state(len);
        enc.encode_bit_tree(&mut self.dist_slot[dstate], 6, slot, ADAPT_SHIFT);
        if slot >= 4 {
            let footer_bits = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << footer_bits;
            let extra = d - base;
            if (slot as usize) < END_POS_MODEL_INDEX {
                let offset = (base - slot) as usize;
                let mut m = 1usize;
                let mut v = extra;
                for _ in 0..footer_bits {
                    let bit = v & 1;
                    enc.encode_bit_adapt(&mut self.spec_pos[offset + m - 1], bit, ADAPT_SHIFT);
                    m = (m << 1) | (bit as usize);
                    v >>= 1;
                }
            } else {
                let direct_bits = footer_bits - 4;
                enc.encode_direct(extra >> 4, direct_bits);
                enc.encode_bit_tree_rev(&mut self.align, 4, extra & 15, ADAPT_SHIFT);
            }
        }
    }

    fn decode_dist(&mut self, dec: &mut RangeDecoder<'_>, len: usize) -> usize {
        let dstate = len_to_dist_state(len);
        let slot = dec.decode_bit_tree(&mut self.dist_slot[dstate], 6, ADAPT_SHIFT);
        if slot < 4 {
            return (slot + 1) as usize;
        }
        let footer_bits = (slot >> 1) - 1;
        let base = (2 | (slot & 1)) << footer_bits;
        let extra = if (slot as usize) < END_POS_MODEL_INDEX {
            let offset = (base - slot) as usize;
            let mut m = 1usize;
            let mut v = 0u32;
            for i in 0..footer_bits {
                let bit = dec.decode_bit_adapt(&mut self.spec_pos[offset + m - 1], ADAPT_SHIFT);
                m = (m << 1) | (bit as usize);
                v |= bit << i;
            }
            v
        } else {
            let direct_bits = footer_bits - 4;
            let hi = dec.decode_direct(direct_bits) << 4;
            let lo = dec.decode_bit_tree_rev(&mut self.align, 4, ADAPT_SHIFT);
            hi | lo
        };
        (base + extra + 1) as usize
    }
}

#[inline(always)]
fn hash4(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH4_BITS)) as usize & HASH4_MASK
}

#[inline(always)]
fn hash3(data: &[u8], pos: usize) -> usize {
    let v = (data[pos] as u32) | ((data[pos + 1] as u32) << 8) | ((data[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH3_BITS)) as usize & HASH3_MASK
}

#[inline(always)]
fn match_len(data: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let mut k = 0usize;
    while k + 8 <= limit {
        let wa = u64::from_le_bytes([
            data[a + k], data[a + k + 1], data[a + k + 2], data[a + k + 3],
            data[a + k + 4], data[a + k + 5], data[a + k + 6], data[a + k + 7],
        ]);
        let wb = u64::from_le_bytes([
            data[b + k], data[b + k + 1], data[b + k + 2], data[b + k + 3],
            data[b + k + 4], data[b + k + 5], data[b + k + 6], data[b + k + 7],
        ]);
        let diff = wa ^ wb;
        if diff != 0 {
            return k + (diff.trailing_zeros() as usize >> 3);
        }
        k += 8;
    }
    while k < limit && data[a + k] == data[b + k] {
        k += 1;
    }
    k
}

#[derive(Clone, Copy)]
struct Match {
    len: usize,
    dist: usize,
    rep_idx: Option<usize>,
}

fn find_best(
    data: &[u8],
    pos: usize,
    reps: &[usize; 4],
    head4: &[u32],
    prev4: &[u32],
    head3: &[u32],
) -> Match {
    let rem = data.len() - pos;
    let limit = rem.min(MAX_MATCH);
    let mut best = Match { len: 0, dist: 0, rep_idx: None };
    if limit < 2 {
        return best;
    }

    // 1. Check repeat offsets first (cheap in bits!)
    for (ri, &rd) in reps.iter().enumerate() {
        if rd > 0 && rd <= pos {
            let l = match_len(data, pos - rd, pos, limit);
            if l >= 2 && (l > best.len || (l == best.len && best.rep_idx.is_none())) {
                best = Match { len: l, dist: rd, rep_idx: Some(ri) };
                if l == limit {
                    return best;
                }
            }
        }
    }

    // 2. Check 3-byte hash for short near matches
    if limit >= 3 {
        let c3 = head3[hash3(data, pos)] as usize;
        if c3 != u32::MAX as usize && pos > c3 && pos - c3 <= WINDOW_SIZE {
            let dist = pos - c3;
            if dist < 65536 {
                let l = match_len(data, c3, pos, limit);
                if l >= 3 && (best.len == 0 || l > best.len + 1) {
                    best = Match { len: l, dist, rep_idx: None };
                }
            }
        }
    }

    // 3. Walk 4-byte hash chain
    if limit >= 4 {
        let mut cur = head4[hash4(data, pos)];
        let min_pos = pos.saturating_sub(WINDOW_SIZE);
        let mut steps = 0usize;
        while cur != u32::MAX && (cur as usize) >= min_pos && steps < MAX_CHAIN {
            let c = cur as usize;
            if c < pos {
                // Quick reject using current best last byte
                if best.len < 4 || data[c + best.len] == data[pos + best.len] {
                    let l = match_len(data, c, pos, limit);
                    if l >= 4 {
                        let dist = pos - c;
                        let better = if best.rep_idx.is_some() {
                            l >= best.len + 2 || (l == best.len + 1 && dist < 4096)
                        } else {
                            l > best.len || (l == best.len && dist < best.dist)
                        };
                        if better {
                            best = Match { len: l, dist, rep_idx: None };
                            if l == limit {
                                break;
                            }
                        }
                    }
                }
            }
            let next = prev4[c & (WINDOW_SIZE - 1)];
            if next >= cur {
                break;
            }
            cur = next;
            steps += 1;
        }
    }
    best
}

#[inline(always)]
fn insert_pos(data: &[u8], pos: usize, head4: &mut [u32], prev4: &mut [u32], head3: &mut [u32]) {
    if pos + 3 <= data.len() {
        head3[hash3(data, pos)] = pos as u32;
    }
    if pos + 4 <= data.len() {
        let h = hash4(data, pos);
        prev4[pos & (WINDOW_SIZE - 1)] = head4[h];
        head4[h] = pos as u32;
    }
}

/// Compress raw bytes using Mode 1 (`LZRC`). Returns payload bytes (without RCMP header).
pub fn compress_payload(data: &[u8]) -> Vec<u8> {
    let mut enc = RangeEncoder::with_capacity(data.len() / 2 + 64);
    if data.is_empty() {
        return enc.finish();
    }

    let mut model = Model::new();
    let mut head4 = vec![u32::MAX; HASH4_SIZE];
    let mut prev4 = vec![u32::MAX; WINDOW_SIZE];
    let mut head3 = vec![u32::MAX; HASH3_SIZE];
    let mut reps = [1usize; 4];
    let mut state = 0usize;
    let mut pos = 0usize;

    while pos < data.len() {
        let pos_state = pos & POS_MASK;
        let prev = if pos > 0 { data[pos - 1] } else { 0 };
        let mut best = find_best(data, pos, &reps, &head4, &prev4, &head3);

        // Short rep0 (1 byte) check when no match >= 2
        let short_rep0 = best.len < 2 && pos >= reps[0] && data[pos - reps[0]] == data[pos];

        // Lazy evaluation: check pos+1 if current match is medium-short
        if best.len >= 2 && best.len < 64 && pos + 1 < data.len() {
            insert_pos(data, pos, &mut head4, &mut prev4, &mut head3);
            let next_best = find_best(data, pos + 1, &reps, &head4, &prev4, &head3);
            let take_lazy = if best.rep_idx.is_some() {
                next_best.len >= best.len + 2
            } else {
                next_best.len >= best.len + 2
                    || (next_best.len == best.len + 1 && next_best.rep_idx.is_some())
            };
            if take_lazy {
                // Emit literal at pos, then advance (pos+1 will find next_best)
                enc.encode_bit_adapt(&mut model.is_match[state][pos_state], 0, ADAPT_SHIFT);
                let matched = state >= 7 && pos >= reps[0];
                let mb = if matched { data[pos - reps[0]] } else { 0 };
                model.encode_lit(&mut enc, prev, data[pos], matched, mb);
                state = state_after_lit(state);
                pos += 1;
                continue;
            }
        } else {
            insert_pos(data, pos, &mut head4, &mut prev4, &mut head3);
        }

        if best.len >= 2 {
            // Skip normal match of len 2 if distance is large (literals are cheaper)
            if best.rep_idx.is_none() && best.len == 2 && best.dist > 128 {
                best.len = 0;
            }
        }

        if best.len >= 2 {
            enc.encode_bit_adapt(&mut model.is_match[state][pos_state], 1, ADAPT_SHIFT);
            if let Some(ri) = best.rep_idx {
                enc.encode_bit_adapt(&mut model.is_rep[state], 1, ADAPT_SHIFT);
                if ri == 0 {
                    enc.encode_bit_adapt(&mut model.is_rep0[state], 0, ADAPT_SHIFT);
                    enc.encode_bit_adapt(&mut model.is_rep0_long[state][pos_state], 1, ADAPT_SHIFT);
                } else {
                    enc.encode_bit_adapt(&mut model.is_rep0[state], 1, ADAPT_SHIFT);
                    if ri == 1 {
                        enc.encode_bit_adapt(&mut model.is_rep1[state], 0, ADAPT_SHIFT);
                        let d = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                    } else if ri == 2 {
                        enc.encode_bit_adapt(&mut model.is_rep1[state], 1, ADAPT_SHIFT);
                        enc.encode_bit_adapt(&mut model.is_rep2[state], 0, ADAPT_SHIFT);
                        let d = reps[2];
                        reps[2] = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                    } else {
                        enc.encode_bit_adapt(&mut model.is_rep1[state], 1, ADAPT_SHIFT);
                        enc.encode_bit_adapt(&mut model.is_rep2[state], 1, ADAPT_SHIFT);
                        let d = reps[3];
                        reps[3] = reps[2];
                        reps[2] = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                    }
                }
                model.rep_len.encode(&mut enc, best.len, pos_state);
                state = state_after_rep(state);
            } else {
                enc.encode_bit_adapt(&mut model.is_rep[state], 0, ADAPT_SHIFT);
                model.match_len.encode(&mut enc, best.len, pos_state);
                model.encode_dist(&mut enc, best.dist, best.len);
                reps[3] = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = best.dist;
                state = state_after_match(state);
            }
            for step in 1..best.len {
                insert_pos(data, pos + step, &mut head4, &mut prev4, &mut head3);
            }
            pos += best.len;
        } else if short_rep0 {
            enc.encode_bit_adapt(&mut model.is_match[state][pos_state], 1, ADAPT_SHIFT);
            enc.encode_bit_adapt(&mut model.is_rep[state], 1, ADAPT_SHIFT);
            enc.encode_bit_adapt(&mut model.is_rep0[state], 0, ADAPT_SHIFT);
            enc.encode_bit_adapt(&mut model.is_rep0_long[state][pos_state], 0, ADAPT_SHIFT);
            state = state_after_short_rep(state);
            pos += 1;
        } else {
            enc.encode_bit_adapt(&mut model.is_match[state][pos_state], 0, ADAPT_SHIFT);
            let matched = state >= 7 && pos >= reps[0];
            let mb = if matched { data[pos - reps[0]] } else { 0 };
            model.encode_lit(&mut enc, prev, data[pos], matched, mb);
            state = state_after_lit(state);
            pos += 1;
        }
    }

    enc.finish()
}

/// Decompress Mode 1 (`LZRC`) payload into `orig_len` bytes.
pub fn decompress_payload(payload: &[u8], orig_len: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(orig_len);
    if orig_len == 0 {
        return Ok(out);
    }
    let mut dec = RangeDecoder::new(payload)?;
    let mut model = Model::new();
    let mut reps = [1usize; 4];
    let mut state = 0usize;

    while out.len() < orig_len {
        let pos = out.len();
        let pos_state = pos & POS_MASK;
        if dec.decode_bit_adapt(&mut model.is_match[state][pos_state], ADAPT_SHIFT) == 0 {
            let prev = if pos > 0 { out[pos - 1] } else { 0 };
            let matched = state >= 7 && pos >= reps[0];
            let mb = if matched { out[pos - reps[0]] } else { 0 };
            let b = model.decode_lit(&mut dec, prev, matched, mb);
            out.push(b);
            state = state_after_lit(state);
        } else if dec.decode_bit_adapt(&mut model.is_rep[state], ADAPT_SHIFT) == 0 {
            let len = model.match_len.decode(&mut dec, pos_state);
            let dist = model.decode_dist(&mut dec, len);
            if dist == 0 || dist > pos || pos + len > orig_len {
                return Err(Error::CorruptStream("lzrc match out of bounds"));
            }
            reps[3] = reps[2];
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = dist;
            for _ in 0..len {
                let b = out[out.len() - dist];
                out.push(b);
            }
            state = state_after_match(state);
        } else {
            let len = if dec.decode_bit_adapt(&mut model.is_rep0[state], ADAPT_SHIFT) == 0 {
                if dec.decode_bit_adapt(&mut model.is_rep0_long[state][pos_state], ADAPT_SHIFT) == 0 {
                    if reps[0] == 0 || reps[0] > pos {
                        return Err(Error::CorruptStream("lzrc short rep0 out of bounds"));
                    }
                    let b = out[pos - reps[0]];
                    out.push(b);
                    state = state_after_short_rep(state);
                    continue;
                }
                model.rep_len.decode(&mut dec, pos_state)
            } else {
                let d = if dec.decode_bit_adapt(&mut model.is_rep1[state], ADAPT_SHIFT) == 0 {
                    let d = reps[1];
                    reps[1] = reps[0];
                    reps[0] = d;
                    d
                } else if dec.decode_bit_adapt(&mut model.is_rep2[state], ADAPT_SHIFT) == 0 {
                    let d = reps[2];
                    reps[2] = reps[1];
                    reps[1] = reps[0];
                    reps[0] = d;
                    d
                } else {
                    let d = reps[3];
                    reps[3] = reps[2];
                    reps[2] = reps[1];
                    reps[1] = reps[0];
                    reps[0] = d;
                    d
                };
                let _ = d;
                model.rep_len.decode(&mut dec, pos_state)
            };
            let dist = reps[0];
            if dist == 0 || dist > pos || pos + len > orig_len {
                return Err(Error::CorruptStream("lzrc rep out of bounds"));
            }
            for _ in 0..len {
                let b = out[out.len() - dist];
                out.push(b);
            }
            state = state_after_rep(state);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lzrc_roundtrip_varied() {
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            b"a".to_vec(),
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_vec(),
            b"the quick brown fox jumps over the lazy dog. ".repeat(500),
            (0..=255u8).cycle().take(4096).collect(),
        ];
        for c in cases {
            let p = compress_payload(&c);
            let d = decompress_payload(&p, c.len()).unwrap();
            assert_eq!(c, d);
        }
    }
}
