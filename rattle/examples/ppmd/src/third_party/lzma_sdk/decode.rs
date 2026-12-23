// SPDX-License-Identifier: Apache-2.0
// Ported from Ppmd7Dec.c of Igor Pavlov's 7-Zip, which follows Dmitry Shkarin's PPMd var.H. Both
// are in the public domain.

//! Decompression.

use crate::Error;
use crate::model::{CONTEXT, Model, OWN, ROOT, block, company, first, more, shorter, total};

const TOP: u32 = 1 << 24;

/// Decompresses one stream.
pub struct Decoder<'a> {
    model: &'a mut Model,
    input: &'a [u8],
    /// The next byte of the input. It can be past the end, where zeros are read.
    at: usize,
    range: u32,
    code: u32,
    context: u32,
    stopped: Option<Stop>,
}

/// Why a decoder can't go on.
#[derive(Clone, Copy)]
enum Stop {
    Mark,
    Error(Error),
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(model: &'a mut Model, input: &'a [u8]) -> Result<Decoder<'a>, Error> {
        if input.len() < 5 {
            return Err(Error::Truncated);
        }
        let code = (input[1] as u32) << 24
            | (input[2] as u32) << 16
            | (input[3] as u32) << 8
            | input[4] as u32;
        if input[0] != 0 || code == 0xffff_ffff {
            return Err(Error::Corrupt);
        }
        model.restart();
        Ok(Decoder {
            model,
            input,
            at: 5,
            range: 0xffff_ffff,
            code,
            context: ROOT,
            stopped: None,
        })
    }

    /// Fills `out` with the next bytes. Returns how many there were before an end mark, if there is
    /// one.
    ///
    /// After an error, some of `out` may have been written.
    pub fn read(&mut self, out: &mut [u8]) -> Result<usize, Error> {
        let mut count = 0;
        if self.stopped.is_none() {
            count = self.fill(out);
            if self.at > self.input.len() {
                self.stopped = Some(Stop::Error(Error::Truncated));
            }
        }
        match self.stopped {
            Some(Stop::Error(error)) => Err(error),
            _ => Ok(count),
        }
    }

    /// Whether the input ends here, as it does after the last byte or the end mark of a stream.
    ///
    /// Without a mark, this can be true some bytes before the end of the data and after it, so it
    /// doesn't tell how long the data is. With one, `read` stops there.
    pub fn is_finished(&self) -> bool {
        self.code == 0 && self.at == self.input.len()
    }

    /// How many bytes of the input were read.
    pub fn position(&self) -> usize {
        self.at.min(self.input.len())
    }

    fn fill(&mut self, out: &mut [u8]) -> usize {
        let mut coder = Coder {
            input: self.input,
            at: self.at,
            range: self.range,
            code: self.code,
        };
        let mut context = self.context;
        let mut written = 0;
        // Past the end of the input there is nothing to find.
        while written < out.len() && coder.at <= coder.input.len() {
            let symbol = step(self.model, &mut coder, &mut context);
            if symbol > 0xff {
                self.stopped = Some(if symbol == MARK {
                    Stop::Mark
                } else {
                    Stop::Error(Error::Corrupt)
                });
                break;
            }
            out[written] = symbol as u8;
            written += 1;
        }
        self.at = coder.at;
        self.range = coder.range;
        self.code = coder.code;
        self.context = context;
        written
    }
}

/// In place of a symbol: the end mark, and what no encoder writes.
const MARK: u32 = 0x100;
const BAD: u32 = 0x101;

/// Decodes a symbol.
#[inline(always)]
fn step(model: &mut Model, coder: &mut Coder, context: &mut u32) -> u32 {
    let longest = *context;
    let unit = model.context(longest);
    let likely = unit[0] & 0xff;
    let count = unit[0] >> 8 & 0xff;
    let more = more(&unit);
    if more != 0 {
        let total = total(&unit);
        coder.range /= total;
        let bound = coder.range * count;
        if coder.code < bound {
            coder.range = bound;
            coder.refill();
            let hit = (2 * count > total) as u32;
            model.hit = hit;
            model.run = model.run.wrapping_add(hit as i32);
            model.last = likely;
            let (state, successor) = model.count_own(longest);
            *context = model.follow(longest, OWN | longest, state, successor);
            return likely;
        }
        coder.code -= bound;
        model.hit = 0;

        let place = block(&unit);
        let mut state = 0;
        let mut size = 0;
        let mut sum = count;
        let mut found = false;
        let start = first(place);
        let words = &model.units[start..start + (more as usize >> 1) * 3 + 1];
        let mut at = 0;
        while at < words.len() {
            let word = words[at];
            let one = word >> 8 & 0xff;
            size = coder.range * one;
            if coder.code < size {
                found = true;
                break;
            }
            coder.code -= size;
            state += 1;
            let other = word >> 24;
            size = coder.range * other;
            if coder.code < size {
                found = true;
                break;
            }
            coder.code -= size;
            sum += one + other;
            state += 1;
            at += 3;
        }
        if found {
            coder.range = size;
            coder.refill();
            let (slot, state, successor) = model.count_other(longest, &unit, (place << 1) + state);
            let symbol = state & 0xff;
            model.last = symbol;
            *context = model.follow(longest, slot, state, successor);
            return symbol;
        }
        size = coder.range * (total - sum);
        if coder.code >= size {
            return BAD;
        }
        coder.range = size;
        model.letter = high(model.last);
    } else {
        let last = high(model.last);
        model.letter = last;
        let around = model.hit
            + (model.run >> 26 & 0x20) as u32
            + company(model.more(shorter(&unit)))
            + 2 * high(likely)
            + last;
        let odds = &mut model.binary[((count - 1) << 6 | around) as usize];
        let bound = (coder.range >> 14) * *odds as u32;
        let less = *odds as u32 - ((*odds as u32 + 32) >> 7);
        if coder.code < bound {
            *odds = (less + 128) as u16;
            coder.range = bound;
            coder.refill_one();
            model.hit = 1;
            model.run = model.run.wrapping_add(1);
            model.last = likely;
            let state = unit[0] + (((count < 128) as u32) << 8);
            model.contexts[(longest as usize) << 2] = state;
            *context = model.follow(longest, OWN | longest, state, unit[1]);
            return likely;
        }
        *odds = less as u16;
        model.first_escape = FIRST_ESCAPE[(less >> 10) as usize & 15] as u32;
        coder.code -= bound;
        coder.range -= bound;
        model.hit = 0;
    }
    leave(model, coder, &unit, context)
}

/// Decodes a symbol that isn't one that has followed this context.
#[inline(never)]
fn leave(model: &mut Model, coder: &mut Coder, unit: &[u32; 4], longest: &mut u32) -> u32 {
    let mut unit = *unit;
    let mut context;
    let mut masked = [0xffu8; 256];
    model.mask(&unit, &mut masked);
    let mut known = more(&unit) + 1;
    loop {
        coder.refill();
        loop {
            model.short += 1;
            context = shorter(&unit);
            if context == 0 {
                return MARK;
            }
            unit = model.context(context);
            if more(&unit) + 1 != known {
                break;
            }
        }
        let (which, escape) = model.escape(&unit, known);
        let (left, sum) = model.candidates(&unit, &masked);
        let total = sum + escape;
        coder.range /= total;
        let mut bound = coder.range * sum;
        if coder.code < bound {
            let mut i = 0;
            let mut candidate;
            let mut size;
            loop {
                candidate = model.list[i & 255];
                size = coder.range * (candidate >> 8 & 0xff);
                if coder.code < size {
                    break;
                }
                coder.code -= size;
                i += 1;
            }
            coder.range = size;
            coder.refill();
            model.escapes[which].settle();
            let symbol = candidate & 0xff;
            model.last = symbol;
            let (slot, state, successor) = model.count_late(context, candidate >> 16);
            *longest = model.learn(*longest, context, slot, state, successor);
            return symbol;
        }
        coder.code -= bound;
        bound = coder.range * escape;
        if coder.code >= bound {
            return BAD;
        }
        coder.range = bound;
        let missed = &mut model.escapes[which];
        missed.sum = missed.sum.wrapping_add(total as u16);
        let mut i = 0;
        while i < left {
            masked[(model.list[i & 255] & 0xff) as usize] = 0;
            i += 1;
        }
        known = more(&unit) + 1;
    }
}

struct Coder<'a> {
    input: &'a [u8],
    at: usize,
    range: u32,
    code: u32,
}

impl<'a> Coder<'a> {
    #[inline(always)]
    fn shift(&mut self) {
        let byte = if self.at < self.input.len() {
            self.input[self.at]
        } else {
            0
        };
        self.at += 1;
        self.code = self.code << 8 | byte as u32;
        self.range <<= 8;
    }

    /// After a symbol that may be as unlikely as 1 in 2^16.
    #[inline(always)]
    fn refill(&mut self) {
        if self.range < TOP {
            self.shift();
            if self.range < TOP {
                self.shift();
            }
        }
    }

    /// After a symbol that is more likely than 1 in 2^8.
    #[inline(always)]
    fn refill_one(&mut self) {
        if self.range < TOP {
            self.shift();
        }
    }
}

/// How likely a new context seems to be left again, by the odds of its parent's only symbol.
pub(crate) static FIRST_ESCAPE: [u8; 16] = [25, 14, 9, 7, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2];

/// 8 for a letter or anything after it, else 0.
#[inline(always)]
pub(crate) fn high(symbol: u32) -> u32 {
    if symbol < 0x40 { 0 } else { 8 }
}

impl Model {
    /// Returns the context for the next symbol, after one was found in the longest context so far.
    #[inline(always)]
    pub(crate) fn follow(&mut self, context: u32, slot: u32, state: u32, successor: u32) -> u32 {
        if self.short == 0 && successor >= CONTEXT {
            successor & !CONTEXT
        } else {
            self.learn(context, context, slot, state, successor)
        }
    }
}
