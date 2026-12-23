// SPDX-License-Identifier: Apache-2.0
// Ported from Ppmd7.c of Igor Pavlov's 7-Zip, which follows Dmitry Shkarin's PPMd var.H. Both are
// in the public domain.

//! The model: what followed each context of up to `order` bytes, in a fixed budget of memory.
//!
//! The model starts again when its memory runs out, so a decoder has to run out at the same byte as
//! the encoder. That makes the original's memory manager a part of the format, and this keeps its
//! books exactly: memory is counted in units of 12 bytes, blocks of units come from 38 free lists,
//! and a copy of the text grows up from the bottom towards them.
//!
//! Where things really are is no part of the format, though, and most of the time goes to cache
//! misses. So a context isn't kept in the unit that it is counted as, but beside others of its own
//! order, as those are the ones that are used one after another. It also has room for its most
//! likely symbol, for which the original has to look in another place.
//!
//! | | word 0 | word 1 | word 2 | word 3 |
//! |---|---|---|---|---|
//! | context | symbol, count, symbols - 1 | its successor | shorter context | total of the counts |
//! | first unit of a block | 0, 0, symbol, count | 0 | its successor | |
//! | other units of a block | symbol, count, symbol, count | successor | successor | |
//!
//! State 0 of a context is in the context itself, and state `i` in unit `i / 2` of its block. The
//! number of the block's first unit is in the bits that the context's words have left. A `slot`
//! says where a state is: `OWN` plus the number of a context, or twice that of a unit, plus one for
//! the second of its states.
//!
//! A successor is `CONTEXT` plus the number of the context one byte longer, or if there is none
//! yet, a position in the text from where to make it. In the shortest context, 0 stands for
//! neither.

use crate::{Error, check};
use std::hint::black_box;

/// A count above this halves all of its context's counts.
pub(crate) const MOST: u32 = 124;

/// Marks a successor that is a context.
pub(crate) const CONTEXT: u32 = 1 << 31;

/// Marks the slot of a context's own state.
pub(crate) const OWN: u32 = 1 << 31;

/// The bits of a word that a number takes.
const NUMBER: u32 = (1 << 28) - 1;

/// With more memory, numbers would not fit.
pub(crate) const MOST_MEMORY: u32 = (NUMBER - SPARE) * UNIT;

/// The longest context that the format allows, in bytes.
const LONGEST: usize = 64;

/// Contexts of one order lie in groups of so many.
const GROUP: u32 = 64;

/// How many contexts there is room for beyond the units, since groups may not be full.
const SPARE: u32 = GROUP * (LONGEST as u32 + 2);

const CLASSES: usize = 38;

/// Bytes in a unit, as the format counts them.
const UNIT: u32 = 12;

/// How many units a block of each class has.
static UNITS: [u8; CLASSES] = SIZES;

const SIZES: [u8; CLASSES] = [
    1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76,
    80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128,
];

/// The smallest class with room for this many units, less one.
static CLASS: [u8; 128] = classes();

const fn classes() -> [u8; 128] {
    let mut table = [0; 128];
    let mut units = 0;
    let mut class = 0;
    while units < 128 {
        if units == SIZES[class] as usize {
            class += 1;
        }
        table[units] = class as u8;
        units += 1;
    }
    table
}

const FIRST_BINARY: [u32; 8] = [
    0x3cdd, 0x1f3f, 0x59bf, 0x48f3, 0x64a1, 0x5abc, 0x6632, 0x6051,
];

/// An estimate of how often a context that has masked symbols is left for a shorter one.
#[derive(Clone, Copy)]
pub(crate) struct Escape {
    pub(crate) sum: u16,
    shift: u8,
    left: u8,
}

impl Escape {
    /// After a symbol was found.
    #[inline(always)]
    pub(crate) fn settle(&mut self) {
        if self.shift < 7 {
            self.left = self.left.wrapping_sub(1);
            if self.left == 0 {
                self.sum = self.sum.wrapping_mul(2);
                self.left = (3u32 << self.shift) as u8;
                self.shift += 1;
            }
        }
    }
}

/// The last of these stands for contexts that all symbols have followed.
const ESCAPES: usize = 25 * 16 + 1;

/// What a stream's bytes are predicted from, for a stream at a time.
///
/// It takes a while to get the memory for one, so use the same for many short streams.
pub struct Model {
    /// Four words for each. The first context is unused, so that 0 can stand for none.
    pub(crate) contexts: Vec<u32>,
    /// Where the next context of each order goes, unless that starts a group.
    places: [u32; LONGEST + 1],
    /// Where the next group goes.
    fresh: u32,

    /// Three words for each. The first unit is unused too.
    pub(crate) units: Vec<u32>,
    /// The first unit that was taken.
    start: u32,
    /// Units from here to `high` were never taken. From there on they were, for contexts.
    low: u32,
    high: u32,
    /// The first free block of each class. Word 1 of a free block is the next one.
    free: [u32; CLASSES],
    /// How often to look for memory before joining free neighbors.
    until_join: u32,

    text: Vec<u8>,
    text_len: u32,
    /// How far the text can grow before it meets the units, in bytes.
    text_end: u32,

    size: u32,
    order: u32,
    /// How much shorter than `order` the current context is.
    pub(crate) short: u32,
    /// What a new context expects of an escape, by the odds of its parent's only symbol.
    pub(crate) first_escape: u32,
    /// Whether the last symbol was the most likely one.
    pub(crate) hit: u32,
    pub(crate) run: i32,
    first_run: i32,
    /// The last symbol.
    pub(crate) last: u32,
    /// 8 if the symbol before was a letter or anything after it, else 0.
    pub(crate) letter: u32,
    pub(crate) escapes: [Escape; ESCAPES],
    /// By count, less one, and then by what is around. Each is the odds that a context's only
    /// symbol follows.
    pub(crate) binary: [u16; 128 * 64],
    /// A context's states that aren't masked, each with its number in the upper half.
    pub(crate) list: [u32; 256],
    /// Gathers what was read only so that the processor would fetch it early.
    touched: u32,
}

/// Allocators round a large block up, and they may ask the system for much more than a small one
/// takes: Rattle's asks for 2 MiB or more at a time. This is enough for all three of a model.
const ROUNDING: usize = 1 << 23;

/// Allocators give a block of this size back to the system. They may keep a smaller one.
const NOT_KEPT: usize = 1 << 26;

/// Whether there is memory for three blocks of these sizes. `vec!` ends the program if there isn't.
fn fits(blocks: [usize; 3]) -> bool {
    let bytes = blocks
        .iter()
        .fold(ROUNDING, |sum, &block| sum.saturating_add(block));
    let mut room = [Vec::<u8>::new(), Vec::new(), Vec::new()];
    // If a large block were kept, the model would get it, and all of that would have to be cleared.
    let fits = bytes > 2 * ROUNDING && room[0].try_reserve_exact(bytes.max(NOT_KEPT)).is_ok()
        || room[0].try_reserve_exact(bytes).is_ok()
        // Linux may refuse one block that is larger than all of its memory, and still give three.
        || (0..3).all(|i| {
            room[i]
                .try_reserve_exact(blocks[i].saturating_add(ROUNDING))
                .is_ok()
        });
    // A compiler may leave out what isn't used.
    drop(black_box(room));
    fits
}

impl Model {
    /// More memory and a higher order make streams smaller, up to a point: 6 and 16 MiB suit a few
    /// megabytes of text, and 8 and 128 MiB a hundred. A stream can only be read with what it was
    /// written with.
    ///
    /// `memory` is in bytes as the format counts them. The model takes about 1.2 times as much on
    /// text, as it fills up, and never more than 2.5 times, but for 100 KB. A later model in the
    /// same process, of less than 24 MiB, can take all of that at once.
    ///
    /// If there isn't enough memory, this gives `Error::Room`. To find that out, it takes a block of
    /// at least that size and gives it back. Other threads may find too little memory meanwhile, and
    /// if they take what it gave back, the program can still end.
    pub fn new(order: u32, memory: u32) -> Result<Model, Error> {
        check(order, memory)?;
        let size = memory;
        let units = size / UNIT;
        let contexts = (units + SPARE) as usize * 4;
        let words = (units + 1) as usize * 3;
        let text = (size - size / 8 / UNIT * 7 * UNIT) as usize;
        if !fits([contexts.saturating_mul(4), words.saturating_mul(4), text]) {
            return Err(Error::Room);
        }
        Ok(Model {
            contexts: vec![0; contexts],
            places: [0; LONGEST + 1],
            fresh: 0,
            units: vec![0; words],
            start: 0,
            low: 0,
            high: 0,
            free: [0; CLASSES],
            until_join: 0,
            text: vec![0; text],
            text_len: 0,
            text_end: 0,
            size,
            order,
            short: 0,
            first_escape: 0,
            hit: 0,
            run: 0,
            first_run: 0,
            last: 0,
            letter: 0,
            escapes: [Escape {
                sum: 0,
                shift: 7,
                left: 64,
            }; ESCAPES],
            binary: [0; 128 * 64],
            list: [0; 256],
            touched: 0,
        })
    }

    /// Forgets everything. Returns the shortest context.
    #[cold]
    #[inline(never)]
    pub(crate) fn restart(&mut self) -> u32 {
        self.free = [0; CLASSES];
        self.until_join = 0;
        self.text_len = 0;
        let end = self.size / UNIT + 1;
        self.start = end - self.size / 8 / UNIT * 7;
        self.text_end = self.size % UNIT + UNIT * (self.start - 1);
        self.short = self.order;
        self.first_run = -(if self.order < 12 {
            self.order as i32
        } else {
            12
        }) - 1;
        self.run = self.first_run;
        self.hit = 0;
        self.last = 0;

        self.places = [0; LONGEST + 1];
        self.fresh = GROUP;
        self.high = end - 1;
        self.low = self.start + 128;
        self.set_context(ROOT, context(1 << 8, 256, 0, 0, self.start, 257));
        let mut i = 0;
        while i < 128 {
            let pair = i << 1 | 1 << 8 | (i << 1 | 1) << 16 | 1 << 24;
            self.set_unit(self.start + i, [pair, 0, 0]);
            i += 1;
        }
        // The context has the first state.
        self.units[first(self.start)] &= 0xffff_0000;

        let mut count = 0;
        while count < 128 {
            let mut i = 0;
            while i < 64 {
                self.binary[count << 6 | i] =
                    ((1 << 14) - FIRST_BINARY[i & 7] / (count as u32 + 2)) as u16;
                i += 1;
            }
            count += 1;
        }
        let mut i = 0;
        while i < ESCAPES - 1 {
            self.escapes[i] = Escape {
                sum: ((5 * (i >> 4) + 10) << 3) as u16,
                shift: 3,
                left: 4,
            };
            i += 1;
        }
        self.escapes[ESCAPES - 1] = Escape {
            sum: 0,
            shift: 7,
            left: 64,
        };
        ROOT
    }

    // Contexts and units, whole.

    #[inline(always)]
    pub(crate) fn context(&self, context: u32) -> [u32; 4] {
        let at = own(context);
        let words = &self.contexts[at..at + 4];
        [words[0], words[1], words[2], words[3]]
    }

    #[inline(always)]
    fn set_context(&mut self, context: u32, to: [u32; 4]) {
        let at = own(context);
        self.contexts[at..at + 4].copy_from_slice(&to);
    }

    #[inline(always)]
    fn unit(&self, unit: u32) -> [u32; 3] {
        let at = first(unit);
        let words = &self.units[at..at + 3];
        [words[0], words[1], words[2]]
    }

    #[inline(always)]
    fn set_unit(&mut self, unit: u32, to: [u32; 3]) {
        let at = first(unit);
        self.units[at..at + 3].copy_from_slice(&to);
    }

    // States.

    /// A state's symbol, and its count times 256.
    #[inline(always)]
    pub(crate) fn state(&self, slot: u32) -> u32 {
        if slot >= OWN {
            self.contexts[own(slot & NUMBER)] & 0xffff
        } else {
            self.units[first(slot >> 1)] >> ((slot & 1) << 4) & 0xffff
        }
    }

    #[inline(always)]
    pub(crate) fn successor(&self, slot: u32) -> u32 {
        if slot >= OWN {
            self.contexts[own(slot & NUMBER) + 1]
        } else {
            self.units[first(slot >> 1) + 1 + (slot & 1) as usize]
        }
    }

    #[inline(always)]
    fn set_successor(&mut self, slot: u32, successor: u32) {
        if slot >= OWN {
            self.contexts[own(slot & NUMBER) + 1] = successor;
        } else {
            self.units[first(slot >> 1) + 1 + (slot & 1) as usize] = successor;
        }
    }

    /// Writes a state in a block.
    #[inline(always)]
    fn set(&mut self, slot: u32, state: u32, successor: u32) {
        let at = first(slot >> 1);
        let unit = &mut self.units[at..at + 3];
        let shift = (slot & 1) << 4;
        unit[0] = unit[0] & !(0xffff << shift) | state << shift;
        unit[(slot & 1) as usize + 1] = successor;
    }

    /// One less than how many symbols have followed the context.
    #[inline(always)]
    pub(crate) fn more(&self, context: u32) -> u32 {
        self.contexts[own(context)] >> 16 & 0xff
    }

    /// The slot of the context's state that has the symbol. One has to.
    #[inline(always)]
    fn find(&self, context: u32, unit: &[u32; 4], symbol: u32) -> u32 {
        if unit[0] & 0xff == symbol {
            return OWN | context;
        }
        let place = block(unit);
        let words = &self.units[first(place)..];
        // Its first state isn't in use, and has 0 as a symbol, which may be the one sought.
        if words[0] >> 16 & 0xff == symbol {
            return place << 1 | 1;
        }
        let mut at = 1;
        loop {
            let word = words[at * 3];
            if word & 0xff == symbol {
                return (place + at as u32) << 1;
            }
            if word >> 16 & 0xff == symbol {
                return (place + at as u32) << 1 | 1;
            }
            at += 1;
        }
    }

    // Memory. These follow the original's order in everything that decides which unit is taken
    // next.

    #[inline(always)]
    fn release(&mut self, block: u32, class: usize) {
        self.units[first(block) + 1] = self.free[class];
        self.free[class] = block;
    }

    /// There has to be one.
    #[inline(always)]
    fn reuse(&mut self, class: usize) -> u32 {
        let block = self.free[class];
        self.free[class] = self.units[first(block) + 1];
        block
    }

    /// Frees units that need not be of one class.
    fn release_units(&mut self, block: u32, units: u32) {
        let mut class = class_of(units);
        if units_of(class) != units {
            class -= 1;
            let first = units_of(class);
            self.release(block + first, (units - first - 1) as usize);
        }
        self.release(block, class);
    }

    /// Frees the end of a block.
    fn shorten(&mut self, block: u32, from: usize, to: usize) {
        let kept = units_of(to);
        self.release_units(block + kept, units_of(from) - kept);
    }

    /// Joins free neighbors.
    #[cold]
    #[inline(never)]
    fn join(&mut self) {
        self.until_join = 255;
        // Makes one list, with 0 in each block's word 0 and its length in word 2.
        let mut head = 0;
        let mut class = 0;
        while class < CLASSES {
            let mut next = self.free[class];
            self.free[class] = 0;
            while next != 0 {
                let after = self.units[first(next) + 1];
                self.set_unit(next, [0, head, units_of(class)]);
                head = next;
                next = after;
            }
            class += 1;
        }
        let mut before = 0;
        let mut next = head;
        while next != 0 {
            let block = next;
            let [_, after, mut units] = self.unit(block);
            next = after;
            if units == 0 {
                if before == 0 {
                    head = next;
                } else {
                    self.units[first(before) + 1] = next;
                }
                continue;
            }
            before = block;
            loop {
                let neighbor = block + units;
                // Word 0 of a unit in use isn't 0.
                if neighbor >= self.low {
                    break;
                }
                let [used, _, more] = self.unit(neighbor);
                if used != 0 {
                    break;
                }
                if units + more >= 0x10000 {
                    break;
                }
                self.units[first(neighbor) + 2] = 0;
                units += more;
                self.units[first(block) + 2] = units;
            }
        }
        let mut next = head;
        while next != 0 {
            let mut block = next;
            let [_, after, mut units] = self.unit(block);
            next = after;
            if units == 0 {
                continue;
            }
            while units > 128 {
                self.release(block, CLASSES - 1);
                block += 128;
                units -= 128;
            }
            self.release_units(block, units);
        }
    }

    /// A block of the class when there is none at hand, or 0 if memory has run out.
    #[cold]
    #[inline(never)]
    fn search(&mut self, class: usize) -> u32 {
        if self.until_join == 0 {
            self.join();
            if self.free[class] != 0 {
                return self.reuse(class);
            }
        }
        let mut larger = class + 1;
        while larger < CLASSES {
            if self.free[larger] != 0 {
                let block = self.reuse(larger);
                self.shorten(block, larger, class);
                return block;
            }
            larger += 1;
        }
        // Takes room from the text.
        self.until_join -= 1;
        let units = units_of(class);
        if self.text_end - self.text_len > UNIT * units {
            self.text_end -= UNIT * units;
            self.start -= units;
            self.start
        } else {
            0
        }
    }

    /// A block of the class, or 0 if memory has run out.
    #[inline]
    fn take(&mut self, class: usize) -> u32 {
        if self.free[class] != 0 {
            return self.reuse(class);
        }
        let units = units_of(class);
        if self.high - self.low >= units {
            let block = self.low;
            self.low += units;
            return block;
        }
        self.search(class)
    }

    /// Room for a context, or 0 if memory has run out.
    #[inline(always)]
    fn take_one(&mut self, order: u32) -> u32 {
        if self.high != self.low {
            self.high -= 1;
        } else {
            let unit = if self.free[0] != 0 {
                self.reuse(0)
            } else {
                self.search(0)
            };
            if unit == 0 {
                return 0;
            }
            // It counts as in use, though nothing is there.
            self.units[first(unit)] = 1;
        }
        let mut place = self.places[order as usize];
        if place & (GROUP - 1) == 0 {
            place = self.fresh;
            self.fresh += GROUP;
        }
        self.places[order as usize] = place + 1;
        place
    }

    // Learning.

    /// Makes the context that follows a state whose successor is a position in the text so far, and
    /// those that follow the same symbol in shorter contexts. `known` is that symbol's slot in the
    /// next shorter one, or 0. Returns the longest, or 0 if memory has run out.
    #[inline(never)]
    fn lengthen(
        &mut self,
        context: u32,
        found: u32,
        symbol: u32,
        position: u32,
        known: u32,
    ) -> u32 {
        // What followed here last time.
        let next = self.text[position as usize] as u32;
        let mut slots = [0; LONGEST];
        let mut new = 0;
        let mut order = self.order;
        if self.short != 0 {
            slots[0] = found;
            new = 1;
            order = self.order + 1 - self.short;
        }
        let mut known = known;
        let mut from = shorter(&self.context(context));
        let mut parent = context;
        while from != 0 {
            parent = from;
            let unit = self.context(from);
            let slot = if known != 0 {
                known
            } else {
                self.find(from, &unit, symbol)
            };
            known = 0;
            let successor = self.successor(slot);
            if successor != position {
                parent = successor & NUMBER;
                if new == 0 {
                    return parent;
                }
                break;
            }
            slots[new] = slot;
            new += 1;
            from = shorter(&unit);
        }

        let unit = self.context(parent);
        let count = if more(&unit) == 0 {
            unit[0] >> 8 & 0xff
        } else {
            let own = (self.state(self.find(parent, &unit, next)) >> 8) - 1;
            let others = total(&unit) - more(&unit) - 1 - own;
            1 + if 2 * own <= others {
                (5 * own > others) as u32
            } else {
                (2 * own + others - 1) / (2 * others) + 1
            }
        };
        while new != 0 {
            new -= 1;
            let longer = self.take_one(order - new as u32);
            if longer == 0 {
                return 0;
            }
            self.set_context(longer, [next | count << 8, position + 1, parent, 0]);
            self.set_successor(slots[new], CONTEXT | longer);
            parent = longer;
        }
        parent
    }

    /// Learns from a state that was found in `context`, a shortened `longest`. Returns the context
    /// for the next symbol.
    #[inline(never)]
    pub(crate) fn learn(
        &mut self,
        longest: u32,
        context: u32,
        found: u32,
        state: u32,
        successor: u32,
    ) -> u32 {
        let (symbol, count) = (state & 0xff, state >> 8);
        let mut next = successor;
        if next >= CONTEXT {
            // That most often takes as long to fetch as all of the below.
            self.touched ^= self.contexts[own(next & NUMBER)];
        }
        let mut known = 0;
        if count < MOST / 4 {
            let shorter = self.contexts[own(context) + 2] & NUMBER;
            if shorter != 0 {
                known = self.learn_shorter(shorter, symbol);
            }
        }
        if self.short == 0 {
            next = self.lengthen(context, found, symbol, successor, known);
            if next == 0 {
                return self.restart();
            }
            self.set_successor(found, CONTEXT | next);
            return next;
        }

        self.text[self.text_len as usize] = symbol as u8;
        self.text_len += 1;
        if self.text_len >= self.text_end {
            return self.restart();
        }
        let mut position = self.text_len;
        if next == 0 {
            // Only in the shortest context.
            self.set_successor(found, position);
            next = context;
        } else {
            if next < CONTEXT {
                next = self.lengthen(context, found, symbol, successor, known);
                if next == 0 {
                    return self.restart();
                }
            } else {
                next &= NUMBER;
            }
            self.short -= 1;
            if self.short == 0 {
                position = CONTEXT | next;
                self.text_len -= (longest != context) as u32;
            }
        }
        if longest != context && !self.add(longest, context, symbol, count, position) {
            return self.restart();
        }
        next
    }

    /// Counts a symbol in the next shorter context too. Returns its slot there.
    #[inline(always)]
    fn learn_shorter(&mut self, context: u32, symbol: u32) -> u32 {
        let unit = self.context(context);
        let count = unit[0] >> 8 & 0xff;
        let at = own(context);
        if unit[0] & 0xff == symbol {
            if more(&unit) == 0 {
                self.contexts[at] += ((count < 32) as u32) << 8;
            } else if count < MOST - 9 {
                self.contexts[at] += 2 << 8;
                self.contexts[at + 3] += 2;
            }
            return OWN | context;
        }
        let mut slot = self.find(context, &unit, symbol);
        let state = self.state(slot);
        if slot == block(&unit) << 1 | 1 {
            if state >> 8 >= count {
                self.lead(context, &unit, slot, state);
                slot = OWN | context;
            }
        } else {
            let before = self.state(slot - 1);
            if state >> 8 >= before >> 8 {
                self.swap(slot, state, before);
                slot -= 1;
            }
        }
        if state >> 8 < MOST - 9 {
            if slot >= OWN {
                self.contexts[at] += 2 << 8;
            } else {
                self.units[first(slot >> 1)] += (2 << 8) << ((slot & 1) << 4);
            }
            self.contexts[at + 3] += 2;
        }
        slot
    }

    /// Swaps a state in a block with the one before it.
    #[inline(always)]
    fn swap(&mut self, slot: u32, state: u32, before: u32) {
        let (one, other) = (self.successor(slot), self.successor(slot - 1));
        self.set(slot, before, other);
        self.set(slot - 1, state, one);
    }

    /// Swaps the first state in a context's block with the context's own.
    #[inline(always)]
    fn lead(&mut self, context: u32, unit: &[u32; 4], slot: u32, state: u32) {
        let successor = self.successor(slot);
        self.set(slot, unit[0] & 0xffff, unit[1]);
        let at = own(context);
        self.contexts[at] = unit[0] & 0xffff_0000 | state;
        self.contexts[at + 1] = successor;
    }

    /// Adds the symbol to each context from `longest` until `context`, which has it. False if
    /// memory has run out.
    #[inline(always)]
    fn add(&mut self, longest: u32, context: u32, symbol: u32, count: u32, successor: u32) -> bool {
        let unit = self.context(context);
        let known = more(&unit) + 1;
        let others = total(&unit) - known - (count - 1);
        let mut longer = longest;
        while longer != context {
            let unit = self.context(longer);
            let states = more(&unit) + 1;
            let mut state = unit[0] & 0xffff;
            let mut place;
            let mut sum;
            if states != 1 {
                place = block(&unit);
                if states & 1 == 0 {
                    let units = states >> 1;
                    let class = class_of(units);
                    if class != class_of(units + 1) {
                        let larger = self.take(class + 1);
                        if larger == 0 {
                            return false;
                        }
                        self.units
                            .copy_within(first(place)..first(place + units), first(larger));
                        self.release(place, class);
                        place = larger;
                    }
                }
                sum = total(&unit);
                sum += (2 * states < known) as u32
                    + 2 * (4 * states <= known && sum <= 8 * states) as u32;
            } else {
                place = self.take(0);
                if place == 0 {
                    return false;
                }
                let first = state >> 8;
                let first = if first < MOST / 4 - 1 {
                    first << 1
                } else {
                    MOST - 4
                };
                state = state & 0xff | first << 8;
                sum = first + self.first_escape + (known > 3) as u32;
            }
            let share = 2 * (sum + 6) * count;
            let all = others + sum;
            let new;
            if share < 6 * all {
                new = 1 + (share > all) as u32 + (share >= 4 * all) as u32;
                sum += 3;
            } else {
                new = 4
                    + (share >= 9 * all) as u32
                    + (share >= 12 * all) as u32
                    + (share >= 15 * all) as u32;
                sum += new;
            }
            let last = place + (states >> 1);
            if states & 1 == 0 {
                self.set_unit(last, [symbol | new << 8, successor, 0]);
            } else if states == 1 {
                self.set_unit(last, [symbol << 16 | new << 24, 0, successor]);
            } else {
                self.set(last << 1 | 1, symbol | new << 8, successor);
            }
            let shorter = shorter(&unit);
            self.set_context(
                longer,
                self::context(state, states + 1, unit[1], shorter, place, sum),
            );
            longer = shorter;
        }
        true
    }

    /// Halves a context's counts, after one became too large, and puts its states in order. The
    /// state found becomes the first.
    #[cold]
    #[inline(never)]
    pub(crate) fn halve(&mut self, context: u32, found: u32) {
        let unit = self.context(context);
        let states = more(&unit) as usize + 1;
        let mut place = block(&unit);
        let shorter = shorter(&unit);
        let mut list = [(0, 0); 256];
        list[0] = (unit[0] & 0xffff, unit[1]);
        let mut at = 0;
        let mut i = 1;
        while i < states {
            let slot = (place << 1) + i as u32;
            if slot == found {
                at = i;
            }
            list[i] = (self.state(slot), self.successor(slot));
            i += 1;
        }
        let first = list[at];
        while at != 0 {
            list[at] = list[at - 1];
            at -= 1;
        }

        // Only the longest contexts may lose symbols.
        let round = (self.short != 0) as u32;
        let mut escape = total(&unit) - (first.0 >> 8);
        let mut sum = ((first.0 >> 8) + 4 + round) >> 1;
        list[0] = (first.0 & 0xff | sum << 8, first.1);
        let mut i = 1;
        while i < states {
            let (state, successor) = list[i];
            escape -= state >> 8;
            let count = ((state >> 8) + round) >> 1;
            sum += count;
            let mut at = i;
            while at != 0 && count > list[at - 1].0 >> 8 {
                list[at] = list[at - 1];
                at -= 1;
            }
            list[at] = (state & 0xff | count << 8, successor);
            i += 1;
        }

        let mut left = states;
        while list[left - 1].0 >> 8 == 0 {
            left -= 1;
        }
        if left != states {
            escape += (states - left) as u32;
            let class = class_of((states as u32 + 1) >> 1);
            if left == 1 {
                let mut count = list[0].0 >> 8;
                loop {
                    escape >>= 1;
                    count = (count + 1) >> 1;
                    if escape <= 1 {
                        break;
                    }
                }
                self.release(place, class);
                self.set_context(
                    context,
                    [list[0].0 & 0xff | count << 8, list[0].1, shorter, 0],
                );
                return;
            }
            let fewer = class_of((left as u32 + 1) >> 1);
            if fewer != class {
                if self.free[fewer] != 0 {
                    let smaller = self.reuse(fewer);
                    self.release(place, class);
                    place = smaller;
                } else {
                    self.shorten(place, class, fewer);
                }
            }
        }
        sum += escape - (escape >> 1);
        self.set_context(
            context,
            self::context(list[0].0, left as u32, list[0].1, shorter, place, sum),
        );
        self.set_unit(place, [list[1].0 << 16, 0, list[1].1]);
        let mut i = 2;
        while i < left {
            let other = if i + 1 < left { list[i + 1] } else { (0, 0) };
            self.set_unit(
                place + (i as u32 >> 1),
                [list[i].0 | other.0 << 16, list[i].1, other.1],
            );
            i += 2;
        }
    }

    // Counting what was found.

    /// Counts the context's own state. There has to be more than one. Returns the state and its
    /// successor.
    #[inline(always)]
    pub(crate) fn count_own(&mut self, context: u32) -> (u32, u32) {
        let at = own(context);
        let unit = &mut self.contexts[at..at + 4];
        unit[0] += 4 << 8;
        unit[3] += 4;
        if unit[0] >> 8 & 0xff > MOST {
            return self.halve_own(context);
        }
        (unit[0] & 0xffff, unit[1])
    }

    #[cold]
    #[inline(never)]
    fn halve_own(&mut self, context: u32) -> (u32, u32) {
        self.halve(context, OWN | context);
        (self.state(OWN | context), self.successor(OWN | context))
    }

    /// Counts a state in the context's block. Returns where it is then, the state and its
    /// successor.
    #[inline(always)]
    pub(crate) fn count_other(
        &mut self,
        context: u32,
        unit: &[u32; 4],
        slot: u32,
    ) -> (u32, u32, u32) {
        self.contexts[own(context) + 3] += 4;
        let state = self.state(slot) + (4 << 8);
        let successor = self.successor(slot);
        let to = if slot == block(unit) << 1 | 1 {
            if state >> 8 <= unit[0] >> 8 & 0xff {
                self.units[first(slot >> 1)] += (4 << 8) << 16;
                return (slot, state, successor);
            }
            self.lead(context, unit, slot, state);
            OWN | context
        } else {
            let before = self.state(slot - 1);
            if state >> 8 <= before >> 8 {
                self.units[first(slot >> 1)] += (4 << 8) << ((slot & 1) << 4);
                return (slot, state, successor);
            }
            self.swap(slot, state, before);
            slot - 1
        };
        if state >> 8 > MOST {
            self.halve(context, to);
            return (
                OWN | context,
                self.state(OWN | context),
                self.successor(OWN | context),
            );
        }
        (to, state, successor)
    }

    /// Counts a state, by its number, that was found after others were masked. Returns the same.
    #[inline(always)]
    pub(crate) fn count_late(&mut self, context: u32, number: u32) -> (u32, u32, u32) {
        self.run = self.first_run;
        let unit = self.context(context);
        self.contexts[own(context) + 3] += 4;
        let slot;
        if number == 0 {
            self.contexts[own(context)] += 4 << 8;
            slot = OWN | context;
        } else {
            slot = (block(&unit) << 1) + number;
            self.units[first(slot >> 1)] += (4 << 8) << ((slot & 1) << 4);
        }
        let state = self.state(slot);
        if state >> 8 > MOST {
            self.halve(context, slot);
            return (
                OWN | context,
                self.state(OWN | context),
                self.successor(OWN | context),
            );
        }
        (slot, state, self.successor(slot))
    }

    // Leaving a context.

    /// Masks a context's symbols.
    #[inline(always)]
    pub(crate) fn mask(&self, unit: &[u32; 4], masked: &mut [u8; 256]) {
        masked[(unit[0] & 0xff) as usize] = 0;
        let more = more(unit) as usize;
        if more == 0 {
            return;
        }
        let at = first(block(unit));
        let words = &self.units[at..at + (more >> 1) * 3 + 1];
        masked[(words[0] >> 16 & 0xff) as usize] = 0;
        let mut at = 3;
        while at < words.len() {
            let word = words[at];
            masked[(word & 0xff) as usize] = 0;
            // The last may not be in use.
            if word >> 24 != 0 {
                masked[(word >> 16 & 0xff) as usize] = 0;
            }
            at += 3;
        }
    }

    /// Lists a context's states that aren't masked. Returns how many there are and the sum of their
    /// counts.
    #[inline(always)]
    pub(crate) fn candidates(&mut self, unit: &[u32; 4], masked: &[u8; 256]) -> (usize, u32) {
        let at = first(block(unit));
        let words = &self.units[at..at + (more(unit) as usize >> 1) * 3 + 1];
        let list = &mut self.list;
        let state = unit[0] & 0xffff;
        let own = masked[(state & 0xff) as usize] as u32;
        list[0] = state;
        let mut left = (own & 1) as usize;
        let mut sum = state >> 8 & own;
        let state = words[0] >> 16;
        let own = masked[(state & 0xff) as usize] as u32;
        list[left] = state | 1 << 16;
        left += (own & 1) as usize;
        sum += state >> 8 & own;
        let mut number = 2;
        let mut at = 3;
        while at < words.len() {
            let word = words[at];
            let state = word & 0xffff;
            let own = masked[(state & 0xff) as usize] as u32;
            list[left & 255] = state | number << 16;
            left += (own & 1) as usize;
            sum += state >> 8 & own;
            let state = word >> 16;
            let own = masked[(state & 0xff) as usize] as u32;
            list[left & 255] = state | (number + 1) << 16;
            left += (own & 1) as usize;
            sum += state >> 8 & own;
            number += 2;
            at += 3;
        }
        // The last may not be in use. Its count is 0 then.
        if left != 0 && list[(left - 1) & 255] >> 8 & 0xff == 0 {
            left -= 1;
        }
        (left, sum)
    }

    /// The estimate for leaving a context when `known` of its symbols are masked: which it is, and
    /// its count.
    #[inline(always)]
    pub(crate) fn escape(&mut self, unit: &[u32; 4], known: u32) -> (usize, u32) {
        let states = more(unit) + 1;
        if states == 256 {
            return (ESCAPES - 1, 1);
        }
        let left = states - known;
        let fewer = left < self.more(shorter(unit)).wrapping_sub(more(unit));
        let which = row(left - 1) << 4
            | fewer as usize
            | ((total(unit) < 11 * states) as usize) << 1
            | ((known > left) as usize) << 2
            | self.letter as usize;
        let estimate: &mut Escape = &mut self.escapes[which];
        let share = estimate.sum >> estimate.shift;
        estimate.sum -= share;
        (which, if share == 0 { 1 } else { share as u32 })
    }
}

/// Where a context's words start.
#[inline(always)]
fn own(context: u32) -> usize {
    (context as usize) << 2
}

/// Where a unit's words start.
#[inline(always)]
pub(crate) fn first(unit: u32) -> usize {
    unit as usize * 3
}

/// The shortest context.
pub(crate) const ROOT: u32 = 1;

// The parts of a context.

#[inline(always)]
fn context(
    state: u32,
    states: u32,
    successor: u32,
    shorter: u32,
    block: u32,
    total: u32,
) -> [u32; 4] {
    [
        state | (states - 1) << 16 | block << 24,
        successor,
        shorter | block >> 24 << 28,
        total | block >> 8 << 16,
    ]
}

/// The first unit of a context's block.
#[inline(always)]
pub(crate) fn block(unit: &[u32; 4]) -> u32 {
    unit[0] >> 24 | unit[3] >> 16 << 8 | unit[2] >> 28 << 24
}

/// One less than how many symbols have followed a context.
#[inline(always)]
pub(crate) fn more(unit: &[u32; 4]) -> u32 {
    unit[0] >> 16 & 0xff
}

/// The context without its first byte, or 0 for the shortest.
#[inline(always)]
pub(crate) fn shorter(unit: &[u32; 4]) -> u32 {
    unit[2] & NUMBER
}

/// What the counts add up to, with the count for leaving the context.
#[inline(always)]
pub(crate) fn total(unit: &[u32; 4]) -> u32 {
    unit[3] & 0xffff
}

#[inline(always)]
fn units_of(class: usize) -> u32 {
    UNITS[class] as u32
}

/// For 1 to 128 units.
#[inline(always)]
fn class_of(units: u32) -> usize {
    CLASS[units as usize - 1] as usize
}

/// How likely an only symbol seems in the context, by how many follow the shorter one, less one.
#[inline(always)]
pub(crate) fn company(more: u32) -> u32 {
    if more == 0 {
        0
    } else if more == 1 {
        2
    } else if more < 11 {
        4
    } else {
        6
    }
}

/// Which row of `escapes` is for this many symbols, less one, that aren't masked.
#[inline(always)]
fn row(left: u32) -> usize {
    ROWS[left as usize & 255] as usize
}

static ROWS: [u8; 256] = rows();

const fn rows() -> [u8; 256] {
    let mut table = [0; 256];
    table[1] = 1;
    table[2] = 2;
    let mut i = 3;
    let mut row = 3;
    let mut left = 1;
    while i < 256 {
        table[i] = row as u8;
        left -= 1;
        if left == 0 {
            row += 1;
            left = row - 2;
        }
        i += 1;
    }
    table
}
