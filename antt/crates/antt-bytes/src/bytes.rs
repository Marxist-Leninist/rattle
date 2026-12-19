// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Numbers, texts and runs of bytes, as the sections of a checked file have them.

#[inline]
pub fn put_uint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

#[inline]
pub fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_uint(out, b.len() as u64);
    out.extend_from_slice(b);
}

#[inline]
pub fn put_str(out: &mut Vec<u8>, s: &str) {
    put_bytes(out, s.as_bytes());
}

/// A cursor over a binary body (the pack's; the artifact's reads blob borrows it).
pub struct Reader<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl<'a> Reader<'a> {
    #[inline]
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.bytes.len() - self.pos < n {
            return Err(format!("cut short at byte {}", self.pos));
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    #[inline]
    pub fn uint(&mut self) -> Result<u64, String> {
        match self.bytes.get(self.pos) {
            Some(&b) if b < 0x80 => {
                self.pos += 1;
                Ok(u64::from(b))
            }
            _ => self.long_uint(),
        }
    }
    fn long_uint(&mut self) -> Result<u64, String> {
        let mut v: u64 = 0;
        let mut shift = 0;
        loop {
            let b = self.take(1)?[0];
            // (the tenth byte holds bit 63 alone: more is a number past u64::MAX, which the shift would cut short)
            if shift >= 64 || (shift == 63 && b > 1) {
                return Err(format!("an integer too long at byte {}", self.pos));
            }
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
        }
    }
    #[inline]
    pub fn hash(&mut self) -> Result<[u8; 32], String> {
        let mut h = [0u8; 32];
        h.copy_from_slice(self.take(32)?);
        Ok(h)
    }
    #[inline]
    pub fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.uint()? as usize;
        self.take(n)
    }
    #[inline]
    pub fn str(&mut self) -> Result<&'a str, String> {
        let b = self.bytes()?;
        std::str::from_utf8(b)
            .map_err(|_| format!("a string that is not UTF-8 before byte {}", self.pos))
    }
}

/// Moves `list` to a block of its own size, for lists of which a check keeps very many. `shrink_to_fit` is not enough: mimalloc leaves a block
/// as it is unless it shrinks to less than half.
pub fn fit<T>(list: &mut Vec<T>) {
    if list.len() < list.capacity() {
        let mut fitted = Vec::with_capacity(list.len());
        fitted.append(list);
        *list = fitted;
    }
}

#[cfg(test)]
mod tests {
    use super::{Reader, put_uint};

    fn read(bytes: &[u8]) -> Result<u64, String> {
        Reader { bytes, pos: 0 }.uint()
    }

    /// Every number comes back from its bytes, u64::MAX's ten among them.
    #[test]
    fn a_number_comes_back_from_its_bytes() {
        for n in [0, 127, 128, 1 << 56, (1 << 63) - 1, 1 << 63, u64::MAX] {
            let mut out = Vec::new();
            put_uint(&mut out, n);
            assert_eq!(read(&out), Ok(n), "{n}");
        }
    }

    /// Ten bytes whose last holds more than bit 63 are a number past u64::MAX: they are refused, not read as what is left of it.
    #[test]
    fn a_number_past_u64_max_is_refused() {
        let past = |tenth: u8| [&[0x80; 9][..], &[tenth]].concat();
        assert_eq!(read(&past(0x01)), Ok(1 << 63));
        // (2^64 would read as 0, and 2^70 - 1 as u64::MAX)
        assert!(read(&past(0x02)).is_err());
        assert!(read(&[&[0xff; 9][..], &[0x7f]].concat()).is_err());
        assert!(read(&past(0x81)).is_err());
        assert!(read(&[0x80; 11]).is_err());
    }
}
