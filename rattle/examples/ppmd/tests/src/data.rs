// SPDX-License-Identifier: Apache-2.0

//! Data of several kinds, which is always the same.

pub const KINDS: [&str; 7] = [
    "zeros", "noise", "text", "runs", "letters", "every", "mixed",
];

pub fn make(kind: &str, size: usize) -> Vec<u8> {
    let mut random = Random::new(1);
    let mut out = Vec::new();
    match kind {
        "zeros" => out.resize(size, 0),
        "noise" => {
            while out.len() < size {
                out.push(random.below(256) as u8);
            }
        }
        "text" => text(&mut random, size, &mut out),
        "runs" => {
            while out.len() < size {
                let (byte, count) = (random.below(256) as u8, 1 + random.below(600));
                out.resize(out.len() + count, byte);
            }
        }
        "letters" => {
            while out.len() < size {
                out.push(b"acgt"[random.below(4)]);
            }
        }
        "every" => {
            while out.len() < size {
                out.push(out.len() as u8);
            }
        }
        "mixed" => {
            while out.len() < size {
                let kind = KINDS[random.below(6)];
                let count = 1 + random.below(9_000);
                out.append(&mut make(kind, count));
            }
        }
        _ => panic!("no such kind"),
    }
    out.truncate(size);
    out
}

/// Sentences of made-up words, some of them far more often than others.
fn text(random: &mut Random, size: usize, out: &mut Vec<u8>) {
    let mut words = Vec::new();
    for _ in 0..1_000 {
        let mut word = Vec::new();
        for _ in 0..2 + random.below(8) {
            let nth = random.below(26) * random.below(26) / 26;
            word.push(b"etaoinshrdlucmfwypvbgkqjxz"[nth]);
        }
        words.push(word);
    }
    while out.len() < size {
        for i in 0..4 + random.below(12) {
            let nth = random.below(1_000) * random.below(1_000) / 1_000;
            let start = out.len();
            out.extend_from_slice(&words[nth]);
            if i == 0 {
                out[start] -= 32;
            }
            if random.below(12) == 0 {
                out.push(b',');
            }
            out.push(b' ');
        }
        out.pop();
        out.extend_from_slice(if random.below(6) == 0 { b".\n" } else { b". " });
    }
}

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Random {
        Random(seed)
    }

    pub fn below(&mut self, limit: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % limit
    }
}
