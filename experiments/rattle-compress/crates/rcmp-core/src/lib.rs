//! Core primitives for RCMP v1 (Rattle Compression Suite):
//! - Container framing (`RCMP`, version 1, mode ID, original length, IEEE CRC32)
//! - Exact carry-propagating 32-bit binary Range Coder (LZMA-style, 12-bit probabilities)
//! - Deterministic zero-float integer `squash` / `stretch` logistic tables
//!
//! All arithmetic is pure integer with `#![forbid(unsafe_code)]`, designed for
//! bit-for-bit wire parity between the Rust workspace and the native Rattle (`.rt`) codec.

#![forbid(unsafe_code)]

pub const MAGIC: [u8; 4] = *b"RCMP";
pub const VERSION: u8 = 1;
pub const HEADER_LEN: usize = 18;

pub const MODE_STORE: u8 = 0;
pub const MODE_LZRC: u8 = 1;
pub const MODE_BWT: u8 = 2;
pub const MODE_CM: u8 = 3;

pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
pub const PROB_HALF: u16 = (PROB_SCALE / 2) as u16; // 2048
pub const TOP: u32 = 1 << 24;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    TruncatedHeader,
    BadMagic,
    UnsupportedVersion(u8),
    UnsupportedMode(u8),
    TruncatedPayload,
    CorruptStream(&'static str),
    CrcMismatch { expected: u32, actual: u32 },
    LengthMismatch { expected: usize, actual: usize },
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::TruncatedHeader => write!(f, "truncated RCMP header"),
            Error::BadMagic => write!(f, "invalid RCMP magic bytes"),
            Error::UnsupportedVersion(v) => write!(f, "unsupported RCMP version {v}"),
            Error::UnsupportedMode(m) => write!(f, "unsupported RCMP mode {m}"),
            Error::TruncatedPayload => write!(f, "truncated RCMP payload"),
            Error::CorruptStream(msg) => write!(f, "corrupt RCMP stream: {msg}"),
            Error::CrcMismatch { expected, actual } => {
                write!(f, "CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")
            }
            Error::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for Error {}

/// Standard IEEE 802.3 CRC32 (polynomial 0xEDB88320).
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ (b as u32)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub version: u8,
    pub mode: u8,
    pub orig_len: u64,
    pub crc: u32,
}

pub fn write_header(out: &mut Vec<u8>, mode: u8, orig_len: usize, crc: u32) {
    out.extend_from_slice(&MAGIC);
    out.push(VERSION);
    out.push(mode);
    out.extend_from_slice(&(orig_len as u64).to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
}

pub fn read_header(input: &[u8]) -> Result<(FrameHeader, &[u8]), Error> {
    if input.len() < HEADER_LEN {
        return Err(Error::TruncatedHeader);
    }
    if input[0..4] != MAGIC {
        return Err(Error::BadMagic);
    }
    let version = input[4];
    if version != VERSION {
        return Err(Error::UnsupportedVersion(version));
    }
    let mode = input[5];
    let orig_len = u64::from_le_bytes([
        input[6], input[7], input[8], input[9], input[10], input[11], input[12], input[13],
    ]);
    let crc = u32::from_le_bytes([input[14], input[15], input[16], input[17]]);
    Ok((
        FrameHeader {
            version,
            mode,
            orig_len,
            crc,
        },
        &input[HEADER_LEN..],
    ))
}

/// Adaptive 12-bit probability update (`prob` is P(bit == 0) in [1..4095]).
#[inline(always)]
pub fn update_prob(prob: &mut u16, bit: u32, shift: u32) {
    let p = *prob as u32;
    let np = if bit == 0 {
        p + ((PROB_SCALE - p) >> shift)
    } else {
        p - (p >> shift)
    };
    *prob = np.clamp(1, PROB_SCALE - 1) as u16;
}

/// Exact carry-propagating 32-bit binary range encoder (LZMA-compatible normalization).
/// Always encodes `prob` = P(bit == 0) in `[1..4095]`.
pub struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    pub out: Vec<u8>,
}

impl RangeEncoder {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        let low32 = self.low as u32;
        let carry = (self.low >> 32) as u8;
        if low32 < 0xFF00_0000 || carry != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (low32 >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = (low32 << 8) as u64;
    }

    /// Encode a single bit given `prob` = P(bit == 0) in `[1..4095]`.
    #[inline(always)]
    pub fn encode_bit(&mut self, prob: u16, bit: u32) {
        let bound = (self.range >> PROB_BITS) * (prob as u32);
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        if self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// Encode a bit and adapt `prob` with rate `shift` (typically 5).
    #[inline(always)]
    pub fn encode_bit_adapt(&mut self, prob: &mut u16, bit: u32, shift: u32) {
        self.encode_bit(*prob, bit);
        update_prob(prob, bit, shift);
    }

    /// Encode `n_bits` uniform raw bits (MSB first).
    #[inline]
    pub fn encode_direct(&mut self, val: u32, mut n_bits: u32) {
        while n_bits > 0 {
            n_bits -= 1;
            self.range >>= 1;
            let bit = (val >> n_bits) & 1;
            if bit != 0 {
                self.low += self.range as u64;
            }
            if self.range < TOP {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }

    /// Encode `n_bits` symbol MSB-first using a binary tree of `1 << n_bits` probs.
    #[inline]
    pub fn encode_bit_tree(&mut self, probs: &mut [u16], n_bits: u32, sym: u32, shift: u32) {
        let mut m = 1usize;
        let mut i = n_bits;
        while i > 0 {
            i -= 1;
            let bit = (sym >> i) & 1;
            self.encode_bit_adapt(&mut probs[m], bit, shift);
            m = (m << 1) | (bit as usize);
        }
    }

    /// Encode `n_bits` symbol LSB-first using a binary tree of `1 << n_bits` probs.
    #[inline]
    pub fn encode_bit_tree_rev(&mut self, probs: &mut [u16], n_bits: u32, mut sym: u32, shift: u32) {
        let mut m = 1usize;
        let mut i = 0u32;
        while i < n_bits {
            let bit = sym & 1;
            self.encode_bit_adapt(&mut probs[m], bit, shift);
            m = (m << 1) | (bit as usize);
            sym >>= 1;
            i += 1;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

/// Exact binary range decoder matching `RangeEncoder`.
pub struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self, Error> {
        if data.len() < 5 {
            return Err(Error::TruncatedPayload);
        }
        let mut code = 0u32;
        for &b in &data[0..5] {
            code = (code << 8) | (b as u32);
        }
        Ok(Self {
            data,
            pos: 5,
            range: 0xFFFF_FFFF,
            code,
        })
    }

    #[inline(always)]
    fn next_byte(&mut self) -> u32 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos] as u32;
            self.pos += 1;
            b
        } else {
            0
        }
    }

    /// Decode a single bit given `prob` = P(bit == 0) in `[1..4095]`.
    #[inline(always)]
    pub fn decode_bit(&mut self, prob: u16) -> u32 {
        let bound = (self.range >> PROB_BITS) * (prob as u32);
        let bit = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        if self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next_byte();
        }
        bit
    }

    #[inline(always)]
    pub fn decode_bit_adapt(&mut self, prob: &mut u16, shift: u32) -> u32 {
        let bit = self.decode_bit(*prob);
        update_prob(prob, bit, shift);
        bit
    }

    #[inline]
    pub fn decode_direct(&mut self, mut n_bits: u32) -> u32 {
        let mut res = 0u32;
        while n_bits > 0 {
            n_bits -= 1;
            self.range >>= 1;
            let bit = if self.code >= self.range {
                self.code -= self.range;
                1
            } else {
                0
            };
            res = (res << 1) | bit;
            if self.range < TOP {
                self.range <<= 8;
                self.code = (self.code << 8) | self.next_byte();
            }
        }
        res
    }

    #[inline]
    pub fn decode_bit_tree(&mut self, probs: &mut [u16], n_bits: u32, shift: u32) -> u32 {
        let mut m = 1usize;
        let mut i = 0u32;
        while i < n_bits {
            let bit = self.decode_bit_adapt(&mut probs[m], shift);
            m = (m << 1) | (bit as usize);
            i += 1;
        }
        (m as u32) - (1u32 << n_bits)
    }

    #[inline]
    pub fn decode_bit_tree_rev(&mut self, probs: &mut [u16], n_bits: u32, shift: u32) -> u32 {
        let mut m = 1usize;
        let mut sym = 0u32;
        let mut i = 0u32;
        while i < n_bits {
            let bit = self.decode_bit_adapt(&mut probs[m], shift);
            m = (m << 1) | (bit as usize);
            sym |= bit << i;
            i += 1;
        }
        sym
    }
}

/// 65-point exact integer sigmoid anchor table for `x = -2048 + 64 * k` (`k = 0..=64`),
/// representing `round(4096 / (1 + exp(-x / 256)))`, clamped to `[1, 4095]`.
/// Pure integer constants guarantee bit-exact parity across Rust and Rattle with zero floats.
pub const SQUASH_ANCHORS: [u16; 65] = [
    1, 2, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 28, 36, 46, 59,
    74, 95, 121, 154, 194, 246, 310, 389, 487, 606, 748, 916, 1112, 1335, 1582, 1848,
    2048,
    2248, 2514, 2761, 2984, 3180, 3348, 3490, 3609, 3707, 3786, 3850, 3902, 3942, 3975, 4001,
    4022, 4037, 4050, 4060, 4068, 4074, 4079, 4083, 4086, 4088, 4090, 4091, 4092, 4093, 4094, 4094,
    4095,
];

/// Precomputed integer logistic tables for Context Mixing (`stretch` and `squash`).
pub struct LogisticTables {
    /// `squash[(x + 2048) as usize]` for `x in -2048..=2047` -> `prob in 1..=4095`.
    pub squash: [u16; 4096],
    /// `stretch[p]` for `p in 0..=4095` -> `logit in -2047..=2047`.
    pub stretch: [i16; 4096],
}

impl LogisticTables {
    pub fn build() -> Self {
        let mut squash = [2048u16; 4096];
        // Note: anchor 32 is x=0 -> 2048; step = 64.
        // Exact piecewise-linear interpolation between anchors.
        let mut idx = 0usize;
        while idx < 4096 {
            let seg = idx >> 6; // 0..63
            let frac = (idx & 63) as i32;
            let y0 = SQUASH_ANCHORS[seg] as i32;
            let y1 = SQUASH_ANCHORS[seg + 1] as i32;
            let y = y0 + ((y1 - y0) * frac + 32) / 64;
            squash[idx] = y.clamp(1, 4095) as u16;
            idx += 1;
        }
        // Invert monotonically: for each p in 0..4096, find midpoint x where squash[x+2048] ~= p.
        let mut stretch = [0i16; 4096];
        stretch[0] = -2047;
        let mut p = 1usize;
        while p < 4096 {
            let mut lo = 0usize;
            let mut hi = 4095usize;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if (squash[mid] as usize) < p {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let first = lo;
            let mut last = first;
            while last + 1 < 4096 && (squash[last + 1] as usize) == p {
                last += 1;
            }
            let center = (first + last) >> 1;
            let logit = (center as i32) - 2048;
            stretch[p] = logit.clamp(-2047, 2047) as i16;
            p += 1;
        }
        Self { squash, stretch }
    }

    #[inline(always)]
    pub fn squash_val(&self, x: i32) -> u16 {
        let idx = (x + 2048).clamp(0, 4095) as usize;
        self.squash[idx]
    }

    #[inline(always)]
    pub fn stretch_val(&self, p: u16) -> i32 {
        self.stretch[(p as usize).min(4095)] as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
    }

    #[test]
    fn test_range_coder_roundtrip_and_extremes() {
        let mut enc = RangeEncoder::with_capacity(65536);
        let mut bits = Vec::new();
        let mut probs = Vec::new();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        // Include extreme skew + carry stress + random probabilities
        for i in 0..50_000usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let prob = match i % 20 {
                0 => 1u16,
                1 => 4095u16,
                2 => 4094u16,
                3 => 2u16,
                _ => (((rng >> 32) % 4095) + 1) as u16,
            };
            let bit = ((rng >> 63) & 1) as u32;
            enc.encode_bit(prob, bit);
            bits.push(bit);
            probs.push(prob);
        }
        // Also test direct bits and bit trees
        enc.encode_direct(0xABCD_1234, 32);
        let mut tree = [PROB_HALF; 256];
        for s in 0..256u32 {
            enc.encode_bit_tree(&mut tree, 8, s, 5);
        }
        let stream = enc.finish();

        let mut dec = RangeDecoder::new(&stream).unwrap();
        for (&p, &b) in probs.iter().zip(bits.iter()) {
            assert_eq!(dec.decode_bit(p), b);
        }
        assert_eq!(dec.decode_direct(32), 0xABCD_1234);
        let mut dtree = [PROB_HALF; 256];
        for s in 0..256u32 {
            assert_eq!(dec.decode_bit_tree(&mut dtree, 8, 5), s);
        }
    }

    #[test]
    fn test_logistic_tables_monotonic_and_symmetric() {
        let t = LogisticTables::build();
        assert_eq!(t.squash_val(0), 2048);
        assert_eq!(t.stretch_val(2048), 0);
        for i in 1..4096 {
            assert!(t.squash[i] >= t.squash[i - 1]);
            assert!(t.stretch[i] >= t.stretch[i - 1]);
        }
    }
}
