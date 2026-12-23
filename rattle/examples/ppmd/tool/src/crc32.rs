// SPDX-License-Identifier: Apache-2.0

//! The checksum of `.7z`, zip and gzip.

pub struct Crc32(u32);

impl Crc32 {
    pub fn new() -> Crc32 {
        Crc32(!0)
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut sum = self.0;
        for &byte in data {
            sum = TABLE[((sum ^ byte as u32) & 0xff) as usize] ^ sum >> 8;
        }
        self.0 = sum;
    }

    pub fn value(&self) -> u32 {
        !self.0
    }
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut sum = Crc32::new();
    sum.update(data);
    sum.value()
}

static TABLE: [u32; 256] = table();

const fn table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut sum = i as u32;
        let mut bit = 0;
        while bit < 8 {
            sum = sum >> 1 ^ if sum & 1 == 1 { 0xedb8_8320 } else { 0 };
            bit += 1;
        }
        table[i] = sum;
        i += 1;
    }
    table
}
