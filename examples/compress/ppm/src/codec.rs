// Copyright 2026 Scott / SG Rattle Compression Contributors
// SPDX-License-Identifier: Apache-2.0

//! Pure, zero-`unsafe` Order-N PPM (Prediction by Partial Matching) compressor
//! and decompressor in the Rattle Rust dialect (also compiles cleanly under
//! standard `rustc`/`cargo`).
//!
//! Features:
//! - Configurable context order `2..=8` (default `6`) and bounded arena memory `4..=64` MiB (default `32`)
//! - Flat index-based arena (`Context` + `StatNode`, 12 bytes each) with deterministic restart when full
//! - Inline single-symbol contexts with adaptive Binary Secondary Escape Estimation (`bin_summ`)
//! - Multi-symbol contexts with adaptive empirical SEE (`hits` / `escapes` scaled to post-exclusion total)
//! - Full 256-bit symbol exclusion (`[u64; 4]`) across all orders down to Order `-1`
//! - Update exclusion (updates only hit context + escaped higher orders) and move-toward-front
//! - 32-bit multi-symbol range coder with 64-bit carry propagation + IEEE CRC-32 integrity check
//! - Self-describing 20-byte `RTPM` v1 container header

const MAGIC: [u8; 4] = [b'R', b'T', b'P', b'M'];
const VERSION: u8 = 1;
const HEADER_LEN: usize = 20;
const MAX_ORDER_CAP: usize = 8;
const NIL: u32 = u32::MAX;

const K_TOP_VALUE: u32 = 1 << 24;
const BIN_SCALE: u32 = 1 << 14;
const MAX_SUMM_FREQ: u16 = 3200;
const MAX_SYM_FREQ: u8 = 120;

// ---------------------------------------------------------------------------
// IEEE 802.3 CRC-32 (zero-dependency)
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let mut i = 0usize;
    while i < data.len() {
        crc ^= data[i] as u32;
        let mut b = 0;
        while b < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            b += 1;
        }
        i += 1;
    }
    !crc
}

// ---------------------------------------------------------------------------
// Multi-Symbol Range Coder (64-bit low + carry cache)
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

    fn encode_freq(&mut self, cum_low: u32, freq: u32, total: u32) {
        let r = self.range / total;
        self.low += (r as u64) * (cum_low as u64);
        self.range = r * freq;
        while self.range < K_TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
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

    fn get_target(&self, total: u32) -> (u32, u32) {
        let r = self.range / total;
        let target = self.code / r;
        (target, r)
    }

    fn decode_update(&mut self, cum_low: u32, freq: u32, r: u32) {
        self.code -= r * cum_low;
        self.range = r * freq;
        while self.range < K_TOP_VALUE {
            self.range <<= 8;
            let b = self.read_byte();
            self.code = (self.code << 8) | (b as u32);
        }
    }
}

// ---------------------------------------------------------------------------
// 256-bit Symbol Exclusion Mask
// ---------------------------------------------------------------------------

struct ExclMask {
    bits: [u64; 4],
    count: u32,
}

impl ExclMask {
    fn new() -> ExclMask {
        ExclMask {
            bits: [0, 0, 0, 0],
            count: 0,
        }
    }

    fn clear(&mut self) {
        self.bits = [0, 0, 0, 0];
        self.count = 0;
    }

    fn contains(&self, sym: u8) -> bool {
        let idx = (sym >> 6) as usize;
        let bit = 1u64 << (sym & 63);
        (self.bits[idx] & bit) != 0
    }

    fn insert(&mut self, sym: u8) {
        let idx = (sym >> 6) as usize;
        let bit = 1u64 << (sym & 63);
        if (self.bits[idx] & bit) == 0 {
            self.bits[idx] |= bit;
            self.count += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// PPM Arena & Statistical Model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Context {
    /// When `num_stats == 1`: child context index (`one_succ`).
    /// When `num_stats >= 2`: head index into `stats` arena.
    head: u32,
    summ_freq: u16,
    num_stats: u16,
    one_sym: u8,
    one_freq: u8,
    _pad: u16,
}

impl Context {
    fn empty() -> Context {
        Context {
            head: NIL,
            summ_freq: 0,
            num_stats: 0,
            one_sym: 0,
            one_freq: 0,
            _pad: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct StatNode {
    next: u32,
    succ: u32,
    sym: u8,
    freq: u8,
    _pad: u16,
}

#[derive(Clone, Copy)]
struct SeeState {
    hits: u16,
    escapes: u16,
}

fn ns_bucket(num_stats: u16) -> usize {
    if num_stats <= 2 {
        0
    } else if num_stats == 3 {
        1
    } else if num_stats == 4 {
        2
    } else if num_stats <= 6 {
        3
    } else if num_stats <= 10 {
        4
    } else if num_stats <= 18 {
        5
    } else if num_stats <= 34 {
        6
    } else {
        7
    }
}

fn char_class(b: u8) -> usize {
    if b >= b'a' && b <= b'z' {
        0
    } else if (b >= b'A' && b <= b'Z') || (b >= b'0' && b <= b'9') {
        1
    } else if b == b' ' || b == b'\n' || b == b'\t' || b == b'\r' {
        2
    } else {
        3
    }
}

struct PpmModel {
    max_order: usize,
    max_contexts: usize,
    max_stats: usize,
    contexts: Vec<Context>,
    stats: Vec<StatNode>,
    chain: [u32; MAX_ORDER_CAP + 1],
    cur_order: usize,
    prev_success: usize,
    /// Binary SEE table: `[min(one_freq, 24)][256]` -> probability of hit in `1..BIN_SCALE-1`
    bin_summ: Vec<u16>,
    /// Multi-symbol SEE table: `8 (ns) * 4 (ratio) * 4 (order) = 128` buckets
    see: Vec<SeeState>,
}

impl PpmModel {
    fn new(max_order: usize, mem_mb: usize) -> PpmModel {
        let mo = if max_order < 2 {
            2
        } else if max_order > MAX_ORDER_CAP {
            MAX_ORDER_CAP
        } else {
            max_order
        };
        let mb = if mem_mb < 4 {
            4
        } else if mem_mb > 64 {
            64
        } else {
            mem_mb
        };
        // Each Context and StatNode is 12 bytes; split budget ~55% contexts, ~45% stats
        let total_bytes = mb * 1024 * 1024;
        let max_contexts = (total_bytes * 55 / 100) / 12;
        let max_stats = (total_bytes * 45 / 100) / 12;

        let mut model = PpmModel {
            max_order: mo,
            max_contexts,
            max_stats,
            contexts: Vec::with_capacity(if max_contexts < 65536 { max_contexts } else { 65536 }),
            stats: Vec::with_capacity(if max_stats < 65536 { max_stats } else { 65536 }),
            chain: [0; MAX_ORDER_CAP + 1],
            cur_order: 0,
            prev_success: 0,
            bin_summ: vec![0u16; 25 * 256],
            see: vec![SeeState { hits: 4, escapes: 2 }; 128],
        };
        model.reset();
        model
    }

    fn reset(&mut self) {
        self.contexts.clear();
        self.stats.clear();
        self.contexts.push(Context::empty()); // root = 0 (order 0)
        self.chain = [0; MAX_ORDER_CAP + 1];
        self.cur_order = 0;
        self.prev_success = 0;

        // Initialize binary SEE probabilities based on frequency & order
        let mut f = 0usize;
        while f < 25 {
            let base_p: u32 = if f <= 1 {
                BIN_SCALE * 52 / 100
            } else if f == 2 {
                BIN_SCALE * 68 / 100
            } else if f == 3 {
                BIN_SCALE * 77 / 100
            } else if f <= 5 {
                BIN_SCALE * 85 / 100
            } else if f <= 10 {
                BIN_SCALE * 91 / 100
            } else {
                BIN_SCALE * 95 / 100
            };
            let mut b = 0usize;
            while b < 256 {
                let order_bonus = ((b >> 5) as u32) * 160;
                let p = if base_p + order_bonus < BIN_SCALE - 64 {
                    base_p + order_bonus
                } else {
                    BIN_SCALE - 64
                };
                self.bin_summ[f * 256 + b] = p as u16;
                b += 1;
            }
            f += 1;
        }

        // Initialize multi-symbol SEE buckets
        let mut idx = 0usize;
        while idx < 128 {
            let nb = idx >> 4;
            let ord_b = idx & 3;
            let init_hits: u16 = 6 + (nb as u16) * 2;
            let init_esc: u16 = 2 + (if ord_b >= 2 { 1 } else { 0 });
            self.see[idx] = SeeState {
                hits: init_hits,
                escapes: init_esc,
            };
            idx += 1;
        }
    }

    fn bin_index(&self, one_freq: u8, order: usize, parent_ns: u16, sym: u8) -> usize {
        let f = if (one_freq as usize) < 25 { one_freq as usize } else { 24 };
        let hi = if order < 8 { order } else { 7 }; // 3 bits
        let p_b = if parent_ns <= 1 {
            0
        } else if parent_ns <= 3 {
            1
        } else if parent_ns <= 10 {
            2
        } else {
            3
        }; // 2 bits
        let cc = char_class(sym); // 2 bits
        let col = (hi << 5) | (p_b << 3) | (self.prev_success << 2) | cc;
        f * 256 + col
    }

    fn see_index(&self, num_stats: u16, eff_total: u32, unexcl_ns: u32, order: usize) -> usize {
        let nb = ns_bucket(num_stats); // 0..8
        let avg = if unexcl_ns > 0 { eff_total / unexcl_ns } else { 1 };
        let rb = if avg < 2 {
            0
        } else if avg < 4 {
            1
        } else if avg < 8 {
            2
        } else {
            3
        };
        let ob = if order <= 1 {
            0
        } else if order <= 3 {
            1
        } else if order <= 5 {
            2
        } else {
            3
        };
        (nb << 4) | (rb << 2) | ob
    }

    fn rescale_context(&mut self, ctx_id: usize) {
        let mut cur = self.contexts[ctx_id].head;
        let mut sum: u16 = 0;
        while cur != NIL {
            let idx = cur as usize;
            let nf = (self.stats[idx].freq + 1) >> 1;
            let nf = if nf == 0 { 1 } else { nf };
            self.stats[idx].freq = nf;
            sum += nf as u16;
            cur = self.stats[idx].next;
        }
        self.contexts[ctx_id].summ_freq = sum;
    }

    /// Increment `sym` in `ctx_id` (already known to contain `sym`) and bubble it forward.
    fn update_hit_context(&mut self, ctx_id: usize, sym: u8) {
        let ns = self.contexts[ctx_id].num_stats;
        if ns == 1 {
            if self.contexts[ctx_id].one_freq < MAX_SYM_FREQ {
                self.contexts[ctx_id].one_freq += 1;
                self.contexts[ctx_id].summ_freq = self.contexts[ctx_id].one_freq as u16;
            }
            return;
        }
        let head = self.contexts[ctx_id].head;
        let mut prev = NIL;
        let mut cur = head;
        while cur != NIL {
            let idx = cur as usize;
            if self.stats[idx].sym == sym {
                let inc: u8 = 2;
                let new_f = self.stats[idx].freq.saturating_add(inc);
                self.stats[idx].freq = new_f;
                self.contexts[ctx_id].summ_freq += inc as u16;
                if prev != NIL && new_f >= self.stats[head as usize].freq {
                    let nxt = self.stats[idx].next;
                    self.stats[prev as usize].next = nxt;
                    self.stats[idx].next = head;
                    self.contexts[ctx_id].head = cur;
                }
                if new_f > MAX_SYM_FREQ || self.contexts[ctx_id].summ_freq > MAX_SUMM_FREQ {
                    self.rescale_context(ctx_id);
                }
                return;
            }
            prev = cur;
            cur = self.stats[idx].next;
        }
    }

    /// Add brand-new `sym` to `ctx_id` (known NOT to contain `sym`) with Pitman-Yor half-count discounting.
    fn add_symbol_to_context(&mut self, ctx_id: usize, sym: u8) {
        let ns = self.contexts[ctx_id].num_stats;
        if ns == 0 {
            self.contexts[ctx_id].num_stats = 1;
            self.contexts[ctx_id].one_sym = sym;
            self.contexts[ctx_id].one_freq = 1;
            self.contexts[ctx_id].summ_freq = 1;
            self.contexts[ctx_id].head = NIL;
            return;
        }
        if ns == 1 {
            let old_sym = self.contexts[ctx_id].one_sym;
            let old_freq = self.contexts[ctx_id].one_freq;
            let old_succ = self.contexts[ctx_id].head;
            let scaled_old = if old_freq <= 1 {
                1
            } else if old_freq < 30 {
                old_freq * 2 - 1
            } else {
                59
            };
            let init_new: u8 = 1;
            let st0 = self.stats.len() as u32;
            self.stats.push(StatNode {
                next: NIL,
                succ: old_succ,
                sym: old_sym,
                freq: scaled_old,
                _pad: 0,
            });
            let st1 = self.stats.len() as u32;
            self.stats.push(StatNode {
                next: st0,
                succ: NIL,
                sym,
                freq: init_new,
                _pad: 0,
            });
            self.contexts[ctx_id].head = st1;
            self.contexts[ctx_id].num_stats = 2;
            self.contexts[ctx_id].summ_freq = (scaled_old as u16) + (init_new as u16);
            return;
        }
        let head = self.contexts[ctx_id].head;
        let init_new: u8 = 1;
        let st = self.stats.len() as u32;
        self.stats.push(StatNode {
            next: head,
            succ: NIL,
            sym,
            freq: init_new,
            _pad: 0,
        });
        self.contexts[ctx_id].head = st;
        self.contexts[ctx_id].num_stats = ns + 1;
        self.contexts[ctx_id].summ_freq += init_new as u16;
        if self.contexts[ctx_id].summ_freq > MAX_SUMM_FREQ {
            self.rescale_context(ctx_id);
        }
    }

    /// Look up or create the successor context of `ctx_id` for `sym`.
    fn get_or_create_succ(&mut self, ctx_id: usize, sym: u8) -> u32 {
        let ns = self.contexts[ctx_id].num_stats;
        if ns == 1 {
            if self.contexts[ctx_id].head == NIL {
                let nid = self.contexts.len() as u32;
                self.contexts.push(Context::empty());
                self.contexts[ctx_id].head = nid;
            }
            return self.contexts[ctx_id].head;
        }
        let mut cur = self.contexts[ctx_id].head;
        while cur != NIL {
            let idx = cur as usize;
            if self.stats[idx].sym == sym {
                if self.stats[idx].succ == NIL {
                    let nid = self.contexts.len() as u32;
                    self.contexts.push(Context::empty());
                    self.stats[idx].succ = nid;
                }
                return self.stats[idx].succ;
            }
            cur = self.stats[idx].next;
        }
        // Invariant guarantees sym is always present; defensive fallback to root
        0
    }

    /// After coding `sym` (found at `found_order`, or `None` if coded at Order `-1`),
    /// apply update exclusion, advance context chain, and restart arena if memory cap reached.
    fn finish_symbol(&mut self, sym: u8, found_order: Option<usize>) {
        // 1. Update exclusion: increment only at found_order; add sym to all escaped higher orders
        let add_from = match found_order {
            Some(fo) => {
                let cid = self.chain[fo] as usize;
                self.update_hit_context(cid, sym);
                fo + 1
            }
            None => 0,
        };
        let mut k = add_from;
        while k <= self.cur_order {
            let cid = self.chain[k] as usize;
            self.add_symbol_to_context(cid, sym);
            k += 1;
        }

        // 2. Check bounded memory cap (leave generous margin for up to max_order+2 allocations per byte)
        if self.contexts.len() + MAX_ORDER_CAP + 4 >= self.max_contexts
            || self.stats.len() + (MAX_ORDER_CAP + 4) * 2 >= self.max_stats
        {
            self.reset();
            return;
        }

        // 3. Advance context chain for next byte
        let next_order = if self.cur_order < self.max_order {
            self.cur_order + 1
        } else {
            self.max_order
        };
        let mut next_chain = [0u32; MAX_ORDER_CAP + 1];
        next_chain[0] = 0;
        let mut j = 0usize;
        while j < next_order {
            let cid = self.chain[j] as usize;
            next_chain[j + 1] = self.get_or_create_succ(cid, sym);
            j += 1;
        }
        self.chain = next_chain;
        self.cur_order = next_order;
    }

    fn encode_symbol(&mut self, rc: &mut RangeEncoder, excl: &mut ExclMask, sym: u8) {
        excl.clear();
        let mut found_order: Option<usize> = None;
        let mut order = self.cur_order as isize;

        while order >= 0 {
            let o = order as usize;
            let cid = self.chain[o] as usize;
            let ctx = self.contexts[cid];
            if ctx.num_stats == 0 {
                order -= 1;
                continue;
            }
            if ctx.num_stats == 1 {
                if excl.contains(ctx.one_sym) {
                    order -= 1;
                    continue;
                }
                let parent_ns = if o > 0 {
                    self.contexts[self.chain[o - 1] as usize].num_stats
                } else {
                    256
                };
                let bidx = self.bin_index(ctx.one_freq, o, parent_ns, ctx.one_sym);
                let p = self.bin_summ[bidx] as u32;
                if sym == ctx.one_sym {
                    rc.encode_freq(0, p, BIN_SCALE);
                    let np = p + ((BIN_SCALE - p) >> 5).max(1);
                    self.bin_summ[bidx] = (if np < BIN_SCALE - 16 { np } else { BIN_SCALE - 16 }) as u16;
                    self.prev_success = 1;
                    found_order = Some(o);
                    break;
                } else {
                    rc.encode_freq(p, BIN_SCALE - p, BIN_SCALE);
                    let np = p.saturating_sub((p >> 5).max(1));
                    self.bin_summ[bidx] = (if np >= 16 { np } else { 16 }) as u16;
                    self.prev_success = 0;
                    excl.insert(ctx.one_sym);
                    order -= 1;
                    continue;
                }
            }

            // Multi-symbol context
            let mut eff_total: u32 = 0;
            let mut unexcl_ns: u32 = 0;
            let mut sym_cum: u32 = 0;
            let mut sym_freq: u32 = 0;
            let mut cur = ctx.head;
            while cur != NIL {
                let st = self.stats[cur as usize];
                if !excl.contains(st.sym) {
                    let f = st.freq as u32;
                    if st.sym == sym {
                        sym_cum = eff_total;
                        sym_freq = f;
                    }
                    eff_total += f;
                    unexcl_ns += 1;
                }
                cur = st.next;
            }
            if eff_total == 0 {
                order -= 1;
                continue;
            }

            let sidx = self.see_index(ctx.num_stats, eff_total, unexcl_ns, o);
            let see = self.see[sidx];
            let esc_raw = ((eff_total as u64) * (see.escapes as u64)) / (see.hits as u64);
            let esc_freq = if esc_raw < 1 {
                1u32
            } else if esc_raw > 4096 {
                4096u32
            } else {
                esc_raw as u32
            };
            let total = eff_total + esc_freq;

            if sym_freq > 0 {
                rc.encode_freq(sym_cum, sym_freq, total);
                let mut h = see.hits + 1;
                let mut e = see.escapes;
                if h >= 64 {
                    h >>= 1;
                    e = (e >> 1).max(1);
                }
                self.see[sidx] = SeeState { hits: h, escapes: e };
                self.prev_success = if sym_freq * 2 >= total { 1 } else { 0 };
                found_order = Some(o);
                break;
            } else {
                rc.encode_freq(eff_total, esc_freq, total);
                let mut h = see.hits;
                let mut e = see.escapes + 1;
                if e >= 64 {
                    e >>= 1;
                    h = (h >> 1).max(1);
                }
                self.see[sidx] = SeeState { hits: h, escapes: e };
                self.prev_success = 0;
                // Add all symbols in this context to exclusion mask
                let mut cur2 = ctx.head;
                while cur2 != NIL {
                    let st = self.stats[cur2 as usize];
                    excl.insert(st.sym);
                    cur2 = st.next;
                }
                order -= 1;
            }
        }

        if found_order.is_none() {
            // Order -1: uniform over remaining unexcluded symbols
            let rem = 256 - excl.count;
            let mut rank = 0u32;
            let mut s = 0usize;
            while s < (sym as usize) {
                if !excl.contains(s as u8) {
                    rank += 1;
                }
                s += 1;
            }
            rc.encode_freq(rank, 1, rem);
            self.prev_success = 0;
        }

        self.finish_symbol(sym, found_order);
    }

    fn decode_symbol(&mut self, rc: &mut RangeDecoder<'_>, excl: &mut ExclMask) -> Result<u8, String> {
        excl.clear();
        let mut found_order: Option<usize> = None;
        let mut decoded: u8 = 0;
        let mut order = self.cur_order as isize;

        while order >= 0 {
            let o = order as usize;
            let cid = self.chain[o] as usize;
            let ctx = self.contexts[cid];
            if ctx.num_stats == 0 {
                order -= 1;
                continue;
            }
            if ctx.num_stats == 1 {
                if excl.contains(ctx.one_sym) {
                    order -= 1;
                    continue;
                }
                let parent_ns = if o > 0 {
                    self.contexts[self.chain[o - 1] as usize].num_stats
                } else {
                    256
                };
                let bidx = self.bin_index(ctx.one_freq, o, parent_ns, ctx.one_sym);
                let p = self.bin_summ[bidx] as u32;
                let (target, r) = rc.get_target(BIN_SCALE);
                if target >= BIN_SCALE {
                    return Err(String::from("corrupt ppm: binary range out of bounds"));
                }
                if target < p {
                    rc.decode_update(0, p, r);
                    let np = p + ((BIN_SCALE - p) >> 5).max(1);
                    self.bin_summ[bidx] = (if np < BIN_SCALE - 16 { np } else { BIN_SCALE - 16 }) as u16;
                    self.prev_success = 1;
                    decoded = ctx.one_sym;
                    found_order = Some(o);
                    break;
                } else {
                    rc.decode_update(p, BIN_SCALE - p, r);
                    let np = p.saturating_sub((p >> 5).max(1));
                    self.bin_summ[bidx] = (if np >= 16 { np } else { 16 }) as u16;
                    self.prev_success = 0;
                    excl.insert(ctx.one_sym);
                    order -= 1;
                    continue;
                }
            }

            // Multi-symbol context
            let mut eff_total: u32 = 0;
            let mut unexcl_ns: u32 = 0;
            let mut cur = ctx.head;
            while cur != NIL {
                let st = self.stats[cur as usize];
                if !excl.contains(st.sym) {
                    eff_total += st.freq as u32;
                    unexcl_ns += 1;
                }
                cur = st.next;
            }
            if eff_total == 0 {
                order -= 1;
                continue;
            }

            let sidx = self.see_index(ctx.num_stats, eff_total, unexcl_ns, o);
            let see = self.see[sidx];
            let esc_raw = ((eff_total as u64) * (see.escapes as u64)) / (see.hits as u64);
            let esc_freq = if esc_raw < 1 {
                1u32
            } else if esc_raw > 4096 {
                4096u32
            } else {
                esc_raw as u32
            };
            let total = eff_total + esc_freq;
            let (target, r) = rc.get_target(total);
            if target >= total {
                return Err(String::from("corrupt ppm: multi-symbol range out of bounds"));
            }

            if target < eff_total {
                let mut cum: u32 = 0;
                let mut cur2 = ctx.head;
                let mut hit_sym: u8 = 0;
                let mut hit_freq: u32 = 0;
                while cur2 != NIL {
                    let st = self.stats[cur2 as usize];
                    if !excl.contains(st.sym) {
                        let f = st.freq as u32;
                        if target < cum + f {
                            hit_sym = st.sym;
                            hit_freq = f;
                            break;
                        }
                        cum += f;
                    }
                    cur2 = st.next;
                }
                if hit_freq == 0 {
                    return Err(String::from("corrupt ppm: failed to locate symbol"));
                }
                rc.decode_update(cum, hit_freq, r);
                let mut h = see.hits + 1;
                let mut e = see.escapes;
                if h >= 64 {
                    h >>= 1;
                    e = (e >> 1).max(1);
                }
                self.see[sidx] = SeeState { hits: h, escapes: e };
                self.prev_success = if hit_freq * 2 >= total { 1 } else { 0 };
                decoded = hit_sym;
                found_order = Some(o);
                break;
            } else {
                rc.decode_update(eff_total, esc_freq, r);
                let mut h = see.hits;
                let mut e = see.escapes + 1;
                if e >= 64 {
                    e >>= 1;
                    h = (h >> 1).max(1);
                }
                self.see[sidx] = SeeState { hits: h, escapes: e };
                self.prev_success = 0;
                let mut cur2 = ctx.head;
                while cur2 != NIL {
                    let st = self.stats[cur2 as usize];
                    excl.insert(st.sym);
                    cur2 = st.next;
                }
                order -= 1;
            }
        }

        if found_order.is_none() {
            let rem = 256 - excl.count;
            if rem == 0 {
                return Err(String::from("corrupt ppm: all symbols excluded"));
            }
            let (target, r) = rc.get_target(rem);
            if target >= rem {
                return Err(String::from("corrupt ppm: order -1 range out of bounds"));
            }
            let mut rank = 0u32;
            let mut s = 0usize;
            while s < 256 {
                if !excl.contains(s as u8) {
                    if rank == target {
                        decoded = s as u8;
                        break;
                    }
                    rank += 1;
                }
                s += 1;
            }
            rc.decode_update(target, 1, r);
            self.prev_success = 0;
        }

        self.finish_symbol(decoded, found_order);
        Ok(decoded)
    }
}

/// Compresses `input` using Order-`order` PPM (clamped to `2..=8`, recommended `5` or `6`)
/// with bounded memory `mem_mb` MiB (clamped to `4..=64`, recommended `32`).
pub fn compress(input: &[u8], order: u8, mem_mb: u8) -> Vec<u8> {
    let ord = if order < 2 { 2 } else if order > MAX_ORDER_CAP as u8 { MAX_ORDER_CAP as u8 } else { order };
    let mb = if mem_mb < 4 { 4 } else if mem_mb > 64 { 64 } else { mem_mb };
    let checksum = crc32(input);

    let mut out = Vec::with_capacity(HEADER_LEN + input.len() / 3 + 64);
    out.extend_from_slice(&MAGIC);
    out.push(VERSION);
    out.push(ord);
    out.push(mb);
    out.push(0); // flags
    out.extend_from_slice(&(input.len() as u64).to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());

    if input.is_empty() {
        return out;
    }

    let mut rc = RangeEncoder::new(input.len() / 3 + 64);
    let mut model = PpmModel::new(ord as usize, mb as usize);
    let mut excl = ExclMask::new();

    let mut i = 0usize;
    while i < input.len() {
        model.encode_symbol(&mut rc, &mut excl, input[i]);
        i += 1;
    }

    rc.finish();
    out.extend_from_slice(&rc.out);
    out
}

/// Decompresses an `RTPM` v1 stream and verifies its IEEE CRC-32 checksum.
pub fn decompress(stream: &[u8]) -> Result<Vec<u8>, String> {
    if stream.len() < HEADER_LEN {
        return Err(String::from("ppm stream too short"));
    }
    if stream[0] != MAGIC[0] || stream[1] != MAGIC[1] || stream[2] != MAGIC[2] || stream[3] != MAGIC[3] {
        return Err(String::from("invalid ppm magic (expected RTPM)"));
    }
    if stream[4] != VERSION {
        return Err(String::from("unsupported ppm format version"));
    }
    let ord = stream[5];
    let mb = stream[6];
    if ord < 2 || ord > MAX_ORDER_CAP as u8 {
        return Err(String::from("invalid ppm order in header"));
    }
    if mb < 4 || mb > 64 {
        return Err(String::from("invalid ppm memory budget in header"));
    }
    let orig_len = u64::from_le_bytes([
        stream[8], stream[9], stream[10], stream[11],
        stream[12], stream[13], stream[14], stream[15],
    ]);
    let expected_crc = u32::from_le_bytes([stream[16], stream[17], stream[18], stream[19]]);
    if orig_len > 512 * 1024 * 1024 {
        return Err(String::from("uncompressed size exceeds 512 MiB safety cap"));
    }
    if orig_len == 0 {
        if expected_crc != crc32(&[]) {
            return Err(String::from("corrupt ppm: crc mismatch on empty payload"));
        }
        return Ok(Vec::new());
    }

    let mut rc = match RangeDecoder::new(&stream[HEADER_LEN..]) {
        Some(r) => r,
        None => return Err(String::from("invalid ppm range decoder header")),
    };
    let mut model = PpmModel::new(ord as usize, mb as usize);
    let mut excl = ExclMask::new();
    let mut out = Vec::with_capacity(orig_len as usize);

    let mut i = 0u64;
    while i < orig_len {
        if rc.eof_overread > 8 {
            return Err(String::from("corrupt ppm: truncated stream"));
        }
        let b = model.decode_symbol(&mut rc, &mut excl)?;
        out.push(b);
        i += 1;
    }

    if rc.eof_overread > 8 {
        return Err(String::from("corrupt ppm: truncated stream"));
    }
    if crc32(&out) != expected_crc {
        return Err(String::from("corrupt ppm: crc32 checksum mismatch"));
    }
    Ok(out)
}
