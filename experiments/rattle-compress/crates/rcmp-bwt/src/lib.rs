//! Mode 2 (`BWT-RC`): Linear-time O(n) SA-IS Burrows-Wheeler Transform +
//! Move-To-Front (MTF) + Bijective Zero-Run-Length (RUNA/RUNB) +
//! Multi-Context Adaptive Binary Range Coder.
//!
//! Uses 4 MiB blocks (4.5x larger than bzip2's 900 KiB limit) and fractional-bit
//! context-conditioned range coding instead of static Huffman blocks.
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero floats, zero external dependencies.

#![forbid(unsafe_code)]

use rcmp_core::{Error, PROB_HALF, RangeDecoder, RangeEncoder};

pub const BLOCK_SIZE: usize = 4 * 1024 * 1024; // 4 MiB blocks
const ADAPT_SHIFT: u32 = 5; // Smooth adaptation for 64-context 2nd-order MTF-1 model
const NUM_CTX: usize = 64;  // 8 prev_class x 8 cur_class

/// Exact linear-time SA-IS (Nong-Zhang-Chan 2009) suffix array construction.
/// Input `s` must end with a unique strictly smallest sentinel `0` at `s[n - 1]`,
/// with all other values in `1..alpha_size`.
fn sais(s: &[u32], alpha_size: usize) -> Vec<usize> {
    let n = s.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![0];
    }
    if n == 2 {
        return if s[0] < s[1] { vec![0, 1] } else { vec![1, 0] };
    }

    // Classify suffixes: true = S-type, false = L-type.
    let mut is_s = vec![false; n];
    is_s[n - 1] = true;
    for i in (0..n - 1).rev() {
        is_s[i] = if s[i] < s[i + 1] {
            true
        } else if s[i] > s[i + 1] {
            false
        } else {
            is_s[i + 1]
        };
    }

    let is_lms = |i: usize, is_s: &[bool]| -> bool { i > 0 && is_s[i] && !is_s[i - 1] };

    // Bucket sizes
    let mut bucket_sizes = vec![0usize; alpha_size];
    for &c in s {
        bucket_sizes[c as usize] += 1;
    }

    let get_heads = |bs: &[usize]| -> Vec<usize> {
        let mut heads = vec![0usize; bs.len()];
        let mut sum = 0usize;
        for (i, &sz) in bs.iter().enumerate() {
            heads[i] = sum;
            sum += sz;
        }
        heads
    };

    let get_tails = |bs: &[usize]| -> Vec<usize> {
        let mut tails = vec![0usize; bs.len()];
        let mut sum = 0usize;
        for (i, &sz) in bs.iter().enumerate() {
            sum += sz;
            tails[i] = sum;
        }
        tails
    };

    let induce = |sa: &mut [usize], s: &[u32], is_s: &[bool], bs: &[usize]| {
        let mut heads = get_heads(bs);
        for i in 0..n {
            let v = sa[i];
            if v != usize::MAX && v > 0 && !is_s[v - 1] {
                let c = s[v - 1] as usize;
                sa[heads[c]] = v - 1;
                heads[c] += 1;
            }
        }
        let mut tails = get_tails(bs);
        for i in (0..n).rev() {
            let v = sa[i];
            if v != usize::MAX && v > 0 && is_s[v - 1] {
                let c = s[v - 1] as usize;
                tails[c] -= 1;
                sa[tails[c]] = v - 1;
            }
        }
    };

    // Step 1: Place all LMS suffixes at the tails of their buckets and induce sort
    let mut sa = vec![usize::MAX; n];
    let mut tails = get_tails(&bucket_sizes);
    for i in 1..n {
        if is_lms(i, &is_s) {
            let c = s[i] as usize;
            tails[c] -= 1;
            sa[tails[c]] = i;
        }
    }
    induce(&mut sa, s, &is_s, &bucket_sizes);

    // Step 2: Assign lexicographical names to sorted LMS substrings
    let mut lms_names = vec![usize::MAX; n];
    let mut cur_name = 0usize;
    let mut prev_lms = usize::MAX;
    for &pos in &sa {
        if pos != usize::MAX && is_lms(pos, &is_s) {
            if prev_lms != usize::MAX {
                let mut diff = false;
                let mut d = 0usize;
                loop {
                    if s[pos + d] != s[prev_lms + d] || is_s[pos + d] != is_s[prev_lms + d] {
                        diff = true;
                        break;
                    }
                    if d > 0 && (is_lms(pos + d, &is_s) || is_lms(prev_lms + d, &is_s)) {
                        break;
                    }
                    d += 1;
                }
                if diff {
                    cur_name += 1;
                }
            }
            lms_names[pos] = cur_name;
            prev_lms = pos;
        }
    }

    let mut summary_s = Vec::new();
    let mut summary_offsets = Vec::new();
    for i in 1..n {
        if lms_names[i] != usize::MAX {
            summary_s.push(lms_names[i] as u32);
            summary_offsets.push(i);
        }
    }

    // Step 3: Sort summary string (recursively only if duplicate names exist)
    let summary_sa = if cur_name + 1 == summary_s.len() {
        let mut ssa = vec![0usize; summary_s.len()];
        for (idx, &name) in summary_s.iter().enumerate() {
            ssa[name as usize] = idx;
        }
        ssa
    } else {
        sais(&summary_s, cur_name + 1)
    };

    // Step 4: Final induced sort using exact LMS order
    sa.fill(usize::MAX);
    let mut tails = get_tails(&bucket_sizes);
    for &idx in summary_sa.iter().rev() {
        let pos = summary_offsets[idx];
        let c = s[pos] as usize;
        tails[c] -= 1;
        sa[tails[c]] = pos;
    }
    induce(&mut sa, s, &is_s, &bucket_sizes);
    sa
}

/// Sentinel-BWT forward transform of `block` (len > 0).
/// Returns `(bwt_bytes_of_len_n, primary_idx_in_0..=n)`.
pub fn bwt_forward(block: &[u8]) -> (Vec<u8>, u32) {
    let n = block.len();
    let mut s = Vec::with_capacity(n + 1);
    for &b in block {
        s.push((b as u32) + 1);
    }
    s.push(0);
    let sa = sais(&s, 257);
    let mut out = Vec::with_capacity(n);
    let mut primary = 0u32;
    for (row, &pos) in sa.iter().enumerate() {
        if pos == 0 {
            primary = row as u32;
        } else {
            out.push(block[pos - 1]);
        }
    }
    (out, primary)
}

/// Exact O(n) LF-mapping inverse of `bwt_forward`.
pub fn bwt_inverse(bwt: &[u8], primary: u32) -> Result<Vec<u8>, Error> {
    let n = bwt.len();
    let p = primary as usize;
    if p > n {
        return Err(Error::CorruptStream("bwt primary index out of range"));
    }
    let mut counts = [0usize; 256];
    for &b in bwt {
        counts[b as usize] += 1;
    }
    // Offset by 1 because sentinel '$' occupies row 0 in sorted suffixes
    let mut cumul = [0usize; 256];
    let mut sum = 1usize;
    for c in 0..256 {
        cumul[c] = sum;
        sum += counts[c];
    }

    let mut lf = vec![0u32; n + 1];
    let mut next = cumul;
    for row in 0..=n {
        if row == p {
            lf[row] = 0;
        } else {
            let bi = if row < p { row } else { row - 1 };
            let b = bwt[bi] as usize;
            lf[row] = next[b] as u32;
            next[b] += 1;
        }
    }

    let mut out = vec![0u8; n];
    let mut row = 0usize;
    for k in (0..n).rev() {
        if row == p {
            return Err(Error::CorruptStream("bwt cycle hit sentinel early"));
        }
        let bi = if row < p { row } else { row - 1 };
        out[k] = bwt[bi];
        row = lf[row] as usize;
    }
    if row != p {
        return Err(Error::CorruptStream("bwt cycle did not end at sentinel"));
    }
    Ok(out)
}

#[inline(always)]
fn mtf_class(mtf_val: u8) -> usize {
    match mtf_val {
        1 => 2,
        2 => 3,
        3..=4 => 4,
        5..=8 => 5,
        9..=16 => 6,
        _ => 7,
    }
}

#[inline(always)]
fn push_ctx(ctx: usize, cls: usize) -> usize {
    ((ctx & 7) << 3) | (cls & 7)
}

struct BwtRangeModel {
    is_zero: [u16; NUM_CTX],
    run_bit: [[u16; 16]; 4], // [last 2 run bits][run_bit_pos]
    is_eob: [u16; NUM_CTX],
    is_one: [u16; NUM_CTX],
    bucket_probs: [[u16; 7]; NUM_CTX],
    extra_1: [[u16; 2]; 8],
    extra_2: [[u16; 4]; 8],
    extra_3: [[u16; 8]; 8],
    extra_4: [u16; 16],
    extra_5: [u16; 32],
    extra_6: [u16; 64],
    extra_7: [u16; 128],
}

impl BwtRangeModel {
    fn new() -> Self {
        Self {
            is_zero: [PROB_HALF; NUM_CTX],
            run_bit: [[PROB_HALF; 16]; 4],
            is_eob: [PROB_HALF; NUM_CTX],
            is_one: [PROB_HALF; NUM_CTX],
            bucket_probs: [[PROB_HALF; 7]; NUM_CTX],
            extra_1: [[PROB_HALF; 2]; 8],
            extra_2: [[PROB_HALF; 4]; 8],
            extra_3: [[PROB_HALF; 8]; 8],
            extra_4: [PROB_HALF; 16],
            extra_5: [PROB_HALF; 32],
            extra_6: [PROB_HALF; 64],
            extra_7: [PROB_HALF; 128],
        }
    }

    fn encode_zero_run(&mut self, enc: &mut RangeEncoder, run: usize, ctx: &mut usize) {
        let mut r = run;
        let mut bit_pos = 0usize;
        let mut run_hist = 0usize;
        while r > 0 {
            enc.encode_bit_adapt(&mut self.is_zero[*ctx], 0, ADAPT_SHIFT);
            let is_b = ((r - 1) & 1) as u32;
            enc.encode_bit_adapt(&mut self.run_bit[run_hist][bit_pos.min(15)], is_b, ADAPT_SHIFT);
            *ctx = push_ctx(*ctx, is_b as usize); // 0 = RUNA, 1 = RUNB
            run_hist = ((run_hist << 1) | (is_b as usize)) & 3;
            bit_pos += 1;
            r = (r - 1) >> 1;
        }
    }

    fn encode_nonzero(&mut self, enc: &mut RangeEncoder, mtf_val: u8, ctx: &mut usize) {
        enc.encode_bit_adapt(&mut self.is_zero[*ctx], 1, ADAPT_SHIFT);
        enc.encode_bit_adapt(&mut self.is_eob[*ctx], 0, ADAPT_SHIFT);
        if mtf_val == 1 {
            enc.encode_bit_adapt(&mut self.is_one[*ctx], 0, ADAPT_SHIFT);
            *ctx = push_ctx(*ctx, 2);
            return;
        }
        enc.encode_bit_adapt(&mut self.is_one[*ctx], 1, ADAPT_SHIFT);
        let v = mtf_val as u32;
        let bucket = (31 - v.leading_zeros()) as usize - 1; // 0..=6
        for b in 0..6 {
            if b == bucket {
                enc.encode_bit_adapt(&mut self.bucket_probs[*ctx][b], 0, ADAPT_SHIFT);
                break;
            } else {
                enc.encode_bit_adapt(&mut self.bucket_probs[*ctx][b], 1, ADAPT_SHIFT);
            }
        }
        let extra = v - (1u32 << (bucket + 1));
        let c8 = *ctx & 7;
        match bucket {
            0 => enc.encode_bit_tree(&mut self.extra_1[c8], 1, extra, ADAPT_SHIFT),
            1 => enc.encode_bit_tree(&mut self.extra_2[c8], 2, extra, ADAPT_SHIFT),
            2 => enc.encode_bit_tree(&mut self.extra_3[c8], 3, extra, ADAPT_SHIFT),
            3 => enc.encode_bit_tree(&mut self.extra_4, 4, extra, ADAPT_SHIFT),
            4 => enc.encode_bit_tree(&mut self.extra_5, 5, extra, ADAPT_SHIFT),
            5 => enc.encode_bit_tree(&mut self.extra_6, 6, extra, ADAPT_SHIFT),
            _ => enc.encode_bit_tree(&mut self.extra_7, 7, extra, ADAPT_SHIFT),
        }
        *ctx = push_ctx(*ctx, mtf_class(mtf_val));
    }

    fn encode_eob(&mut self, enc: &mut RangeEncoder, ctx: usize) {
        enc.encode_bit_adapt(&mut self.is_zero[ctx], 1, ADAPT_SHIFT);
        enc.encode_bit_adapt(&mut self.is_eob[ctx], 1, ADAPT_SHIFT);
    }
}

fn encode_block(block: &[u8], enc: &mut RangeEncoder) {
    let (bwt, primary) = bwt_forward(block);
    enc.encode_direct(block.len() as u32, 24);
    enc.encode_direct(primary, 24);

    let mut present = [false; 256];
    for &b in &bwt {
        present[b as usize] = true;
    }
    let mut mtf = Vec::with_capacity(256);
    for c in 0..256 {
        let bit = if present[c] { 1u32 } else { 0u32 };
        enc.encode_direct(bit, 1);
        if present[c] {
            mtf.push(c as u8);
        }
    }

    let mut model = BwtRangeModel::new();
    let mut ctx = 0usize;
    let mut zero_run = 0usize;

    for &b in &bwt {
        let mut idx = 0usize;
        while mtf[idx] != b {
            idx += 1;
        }
        if idx == 0 {
            zero_run += 1;
        } else {
            if zero_run > 0 {
                model.encode_zero_run(enc, zero_run, &mut ctx);
                zero_run = 0;
            }
            // MTF-1 (sticky zero): idx == 1 swaps into slot 0; idx >= 2 moves to slot 1
            let sym = mtf[idx];
            if idx == 1 {
                mtf[1] = mtf[0];
                mtf[0] = sym;
            } else {
                let mut j = idx;
                while j > 1 {
                    mtf[j] = mtf[j - 1];
                    j -= 1;
                }
                mtf[1] = sym;
            }
            model.encode_nonzero(enc, idx as u8, &mut ctx);
        }
    }
    if zero_run > 0 {
        model.encode_zero_run(enc, zero_run, &mut ctx);
    }
    model.encode_eob(enc, ctx);
}

fn decode_block(dec: &mut RangeDecoder<'_>, expected_rem: usize) -> Result<Vec<u8>, Error> {
    let block_len = dec.decode_direct(24) as usize;
    if block_len == 0 || block_len > BLOCK_SIZE || block_len > expected_rem {
        return Err(Error::CorruptStream("bwt invalid block length"));
    }
    let primary = dec.decode_direct(24);
    let mut mtf = Vec::with_capacity(256);
    for c in 0..256 {
        if dec.decode_direct(1) != 0 {
            mtf.push(c as u8);
        }
    }
    if mtf.is_empty() {
        return Err(Error::CorruptStream("bwt empty alphabet"));
    }

    let mut model = BwtRangeModel::new();
    let mut bwt = Vec::with_capacity(block_len);
    let mut ctx = 0usize;
    let mut run_shift = 0u32;
    let mut run_acc = 0usize;
    let mut run_hist = 0usize;

    loop {
        if dec.decode_bit_adapt(&mut model.is_zero[ctx], ADAPT_SHIFT) == 0 {
            let is_b = dec.decode_bit_adapt(&mut model.run_bit[run_hist][(run_shift as usize).min(15)], ADAPT_SHIFT);
            let add = ((is_b as usize) + 1)
                .checked_shl(run_shift)
                .ok_or(Error::CorruptStream("bwt zero run overflow"))?;
            run_acc = run_acc
                .checked_add(add)
                .ok_or(Error::CorruptStream("bwt zero run overflow"))?;
            if bwt.len() + run_acc > block_len {
                return Err(Error::CorruptStream("bwt zero run exceeds block"));
            }
            ctx = push_ctx(ctx, is_b as usize);
            run_hist = ((run_hist << 1) | (is_b as usize)) & 3;
            run_shift += 1;
        } else {
            if run_acc > 0 {
                let sym = mtf[0];
                bwt.resize(bwt.len() + run_acc, sym);
                run_acc = 0;
                run_shift = 0;
                run_hist = 0;
            }
            if dec.decode_bit_adapt(&mut model.is_eob[ctx], ADAPT_SHIFT) != 0 {
                break;
            }
            let idx = if dec.decode_bit_adapt(&mut model.is_one[ctx], ADAPT_SHIFT) == 0 {
                ctx = push_ctx(ctx, 2);
                1usize
            } else {
                let mut bucket = 6usize;
                for b in 0..6 {
                    if dec.decode_bit_adapt(&mut model.bucket_probs[ctx][b], ADAPT_SHIFT) == 0 {
                        bucket = b;
                        break;
                    }
                }
                let c8 = ctx & 7;
                let extra = match bucket {
                    0 => dec.decode_bit_tree(&mut model.extra_1[c8], 1, ADAPT_SHIFT),
                    1 => dec.decode_bit_tree(&mut model.extra_2[c8], 2, ADAPT_SHIFT),
                    2 => dec.decode_bit_tree(&mut model.extra_3[c8], 3, ADAPT_SHIFT),
                    3 => dec.decode_bit_tree(&mut model.extra_4, 4, ADAPT_SHIFT),
                    4 => dec.decode_bit_tree(&mut model.extra_5, 5, ADAPT_SHIFT),
                    5 => dec.decode_bit_tree(&mut model.extra_6, 6, ADAPT_SHIFT),
                    _ => dec.decode_bit_tree(&mut model.extra_7, 7, ADAPT_SHIFT),
                };
                let v = ((1u32 << (bucket + 1)) + extra) as usize;
                ctx = push_ctx(ctx, mtf_class(v as u8));
                v
            };
            if idx >= mtf.len() || bwt.len() >= block_len {
                return Err(Error::CorruptStream("bwt mtf index out of bounds"));
            }
            let sym = mtf[idx];
            if idx == 1 {
                mtf[1] = mtf[0];
                mtf[0] = sym;
            } else {
                let mut j = idx;
                while j > 1 {
                    mtf[j] = mtf[j - 1];
                    j -= 1;
                }
                mtf[1] = sym;
            }
            bwt.push(sym);
        }
    }

    if bwt.len() != block_len {
        return Err(Error::CorruptStream("bwt decoded length mismatch"));
    }
    bwt_inverse(&bwt, primary)
}

/// Compress raw bytes using Mode 2 (`BWT-RC`) in 4 MiB blocks.
pub fn compress_payload(data: &[u8]) -> Vec<u8> {
    let mut enc = RangeEncoder::with_capacity(data.len() / 2 + 64);
    for chunk in data.chunks(BLOCK_SIZE) {
        encode_block(chunk, &mut enc);
    }
    enc.finish()
}

/// Decompress Mode 2 (`BWT-RC`) payload into `orig_len` bytes.
pub fn decompress_payload(payload: &[u8], orig_len: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(orig_len);
    if orig_len == 0 {
        return Ok(out);
    }
    let mut dec = RangeDecoder::new(payload)?;
    while out.len() < orig_len {
        let block = decode_block(&mut dec, orig_len - out.len())?;
        out.extend_from_slice(&block);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sais_bwt_roundtrip_edge_cases() {
        let cases: Vec<Vec<u8>> = vec![
            b"a".to_vec(),
            b"aa".to_vec(),
            b"aba".to_vec(),
            b"banana".to_vec(),
            b"mississippi".to_vec(),
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_vec(),
            b"abababababababababababababab".to_vec(),
            (0..=255u8).collect(),
            b"the quick brown fox jumps over the lazy dog. ".repeat(300),
        ];
        for c in cases {
            let (bwt, p) = bwt_forward(&c);
            let rec = bwt_inverse(&bwt, p).unwrap();
            assert_eq!(c, rec);
            let enc = compress_payload(&c);
            let dec = decompress_payload(&enc, c.len()).unwrap();
            assert_eq!(c, dec);
        }
    }
}
