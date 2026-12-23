// SPDX-License-Identifier: Apache-2.0
// Ported from Ppmd7Enc.c of Igor Pavlov's 7-Zip, which follows Dmitry Shkarin's PPMd var.H. Both
// are in the public domain.

//! Compression.

use crate::decode::{FIRST_ESCAPE, high};
use crate::model::{Model, OWN, ROOT, block, company, more, shorter, total};

const TOP: u32 = 1 << 24;

/// Compresses one stream.
pub struct Encoder<'a> {
    model: &'a mut Model,
    coder: Coder,
    context: u32,
}

impl<'a> Encoder<'a> {
    pub(crate) fn new(model: &'a mut Model) -> Encoder<'a> {
        model.restart();
        let coder = Coder {
            low: 0,
            range: 0xffff_ffff,
            held: 0,
            count: 1,
            out: Vec::new(),
        };
        Encoder {
            model,
            coder,
            context: ROOT,
        }
    }

    /// Adds data to the stream.
    pub fn write(&mut self, data: &[u8]) {
        for &byte in data {
            self.context = put(self.model, &mut self.coder, self.context, byte as u32);
        }
    }

    /// Takes the part of the stream that was made since the last such call.
    pub fn take(&mut self) -> Vec<u8> {
        let mut part = Vec::new();
        part.append(&mut self.coder.out);
        part
    }

    /// Ends the stream and returns what is left of it.
    pub fn finish(mut self) -> Vec<u8> {
        self.coder.flush();
        self.coder.out
    }

    /// Like `finish`, but first writes a mark by which a decoder can tell where the data ends.
    /// 7-Zip writes none.
    pub fn finish_with_mark(mut self) -> Vec<u8> {
        put(self.model, &mut self.coder, self.context, END);
        self.finish()
    }
}

/// In place of a symbol.
const END: u32 = 256;

/// Codes a symbol and returns the context for the next.
#[inline(always)]
fn put(model: &mut Model, coder: &mut Coder, longest: u32, symbol: u32) -> u32 {
    let mut context = longest;
    let mut unit = model.context(context);
    let first = unit[0] & 0xff;
    let count = unit[0] >> 8 & 0xff;
    let more = more(&unit);
    if more != 0 {
        let total = total(&unit);
        coder.range /= total;
        if first == symbol {
            coder.range *= count;
            coder.refill();
            let hit = (2 * count > total) as u32;
            model.hit = hit;
            model.run = model.run.wrapping_add(hit as i32);
            model.last = symbol;
            let (state, successor) = model.count_own(context);
            return model.follow(context, OWN | context, state, successor);
        }
        model.hit = 0;
        let mut sum = count;
        let mut slot = block(&unit) << 1;
        let last = slot + more;
        while slot != last {
            slot += 1;
            let state = model.state(slot);
            let own = state >> 8;
            if state & 0xff == symbol {
                coder.low += (sum * coder.range) as u64;
                coder.range *= own;
                coder.refill();
                model.last = symbol;
                let (slot, state, successor) = model.count_other(context, &unit, slot);
                return model.follow(context, slot, state, successor);
            }
            sum += own;
        }
        coder.low += (sum * coder.range) as u64;
        coder.range *= total - sum;
        model.letter = high(model.last);
    } else {
        let last = high(model.last);
        model.letter = last;
        let around = model.hit
            + (model.run >> 26 & 0x20) as u32
            + company(model.more(shorter(&unit)))
            + 2 * high(first)
            + last;
        let odds = &mut model.binary[((count - 1) << 6 | around) as usize];
        let bound = (coder.range >> 14) * *odds as u32;
        let less = *odds as u32 - ((*odds as u32 + 32) >> 7);
        if first == symbol {
            *odds = (less + 128) as u16;
            coder.range = bound;
            coder.refill();
            model.hit = 1;
            model.run = model.run.wrapping_add(1);
            model.last = symbol;
            let state = unit[0] + (((count < 128) as u32) << 8);
            model.contexts[(context as usize) << 2] = state;
            return model.follow(context, OWN | context, state, unit[1]);
        }
        *odds = less as u16;
        model.first_escape = FIRST_ESCAPE[(less >> 10) as usize & 15] as u32;
        coder.low += bound as u64;
        coder.range -= bound;
        model.hit = 0;
    }

    let mut masked = [0xffu8; 256];
    model.mask(&unit, &mut masked);
    let mut known = more + 1;
    loop {
        coder.refill();
        loop {
            model.short += 1;
            context = shorter(&unit);
            if context == 0 {
                // Only the end mark gets here.
                return longest;
            }
            unit = model.context(context);
            if self::more(&unit) + 1 != known {
                break;
            }
        }
        let (which, escape) = model.escape(&unit, known);
        let (left, sum) = model.candidates(&unit, &masked);
        let total = sum + escape;
        coder.range /= total;
        let mut below = 0;
        let mut i = 0;
        while i < left {
            let candidate = model.list[i & 255];
            let own = candidate >> 8 & 0xff;
            if candidate & 0xff == symbol {
                coder.low += (below * coder.range) as u64;
                coder.range *= own;
                coder.refill();
                model.escapes[which].settle();
                model.last = symbol;
                let (slot, state, successor) = model.count_late(context, candidate >> 16);
                return model.learn(longest, context, slot, state, successor);
            }
            masked[(candidate & 0xff) as usize] = 0;
            below += own;
            i += 1;
        }
        coder.low += (below * coder.range) as u64;
        coder.range *= escape;
        let missed = &mut model.escapes[which];
        missed.sum = missed.sum.wrapping_add(total as u16);
        known = self::more(&unit) + 1;
    }
}

struct Coder {
    low: u64,
    range: u32,
    /// The last byte that a carry can still change, and with it how many bytes are held back. After
    /// the first, they are all 0xff.
    held: u8,
    count: u64,
    out: Vec<u8>,
}

impl Coder {
    #[inline(always)]
    fn refill(&mut self) {
        while self.range < TOP {
            self.range <<= 8;
            self.shift();
        }
    }

    #[inline(never)]
    fn shift(&mut self) {
        if self.low < 0xff00_0000 || self.low > 0xffff_ffff {
            let carry = (self.low >> 32) as u8;
            self.out.push(self.held.wrapping_add(carry));
            while self.count > 1 {
                self.out.push(0xffu8.wrapping_add(carry));
                self.count -= 1;
            }
            self.count = 0;
            self.held = (self.low >> 24) as u8;
        }
        self.count += 1;
        self.low = (self.low & 0x00ff_ffff) << 8;
    }

    fn flush(&mut self) {
        let mut i = 0;
        while i < 5 {
            self.shift();
            i += 1;
        }
    }
}
