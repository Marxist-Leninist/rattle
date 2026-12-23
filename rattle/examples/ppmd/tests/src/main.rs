// SPDX-License-Identifier: Apache-2.0

//! Tests the codec on data that it makes up. What it prints has to be `expected.txt`.
//!
//! `against_pyppmd.py` has two more uses for it. `tests data KIND SIZE` writes such data, and
//! `tests serve` packs and reads what it is sent.

mod data;
mod serve;

use data::{KINDS, Random, make};
use ppmd::{Error, MAX_MEMORY, MAX_ORDER, MIN_MEMORY, MIN_ORDER, Model, compress, decompress};
use std::io::{self, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "data" {
        let data = make(&args[2], args[3].parse().unwrap());
        io::stdout().write_all(&data).unwrap();
        return;
    }
    if args.len() == 2 && args[1] == "serve" {
        return serve::serve();
    }
    known_streams();
    println!("{} round trips", round_trips());
    println!("{} parts", parts());
    println!("{} wrong settings", settings());
    println!("{} cut streams", cut());
    println!("{} damaged streams", damaged());
}

/// Prints how long some streams are and their checksums. pyppmd has written the same.
fn known_streams() {
    for (size, order, memory) in [
        (0, 6, 1 << 24),
        (1, 6, 1 << 24),
        (1_000, 2, 1 << 11),
        (20_000, 64, 1 << 20),
        (50_000, 6, 1 << 24),
        (50_000, 16, 1 << 17),
        (100_000, 3, 1 << 14),
        (100_000, 16, 1 << 19),
        (50_000, 11, 1 << 18),
    ] {
        for kind in KINDS {
            let data = make(kind, size);
            let packed = compress(&data, order, memory).unwrap();
            println!(
                "{kind} {size} {order} {memory}: {} {:08x}",
                packed.len(),
                checksum(&packed)
            );
            assert!(decompress(&packed, size, order, memory).unwrap() == data);
        }
    }
}

/// CRC-32, a bit at a time.
fn checksum(data: &[u8]) -> u32 {
    let mut sum = !0u32;
    for &byte in data {
        sum ^= byte as u32;
        for _ in 0..8 {
            sum = sum >> 1 ^ if sum & 1 == 1 { 0xedb8_8320 } else { 0 };
        }
    }
    !sum
}

/// Packs and unpacks every kind of data in many sizes, all with a model that has seen the one
/// before.
fn round_trips() -> usize {
    let mut count = 0;
    for (order, memory) in [
        (2, 1 << 11),
        (5, 1 << 13),
        (6, 1 << 20),
        (13, 50_000),
        (64, 1 << 16),
    ] {
        let mut model = Model::new(order, memory).unwrap();
        for kind in KINDS {
            let data = make(kind, 5_000);
            let mut size = 0;
            while size <= data.len() {
                let packed = model.compress(&data[..size]);
                assert!(model.decompress(&packed, size).unwrap() == data[..size]);
                count += 1;
                size += if size < 40 { 1 } else { size / 3 };
            }
        }
    }
    count
}

/// Writes and reads streams in parts, with an end mark or without.
fn parts() -> usize {
    let mut count = 0;
    let mut random = Random::new(2);
    let mut model = Model::new(8, 1 << 17).unwrap();
    for kind in KINDS {
        let data = make(kind, 30_000);
        let whole = model.compress(&data);
        for marked in [false, true] {
            let mut encoder = model.encoder();
            let mut packed = Vec::new();
            let mut at = 0;
            while at < data.len() {
                let end = (at + random.below(3_000)).min(data.len());
                encoder.write(&data[at..end]);
                packed.append(&mut encoder.take());
                at = end;
            }
            packed.append(&mut if marked {
                encoder.finish_with_mark()
            } else {
                encoder.finish()
            });
            assert!(marked || packed == whole);

            let mut decoder = model.decoder(&packed).unwrap();
            let mut out = vec![0; data.len() + 10];
            let mut at = 0;
            loop {
                let limit = if marked { out.len() } else { data.len() };
                let end = (at + 1 + random.below(3_000)).min(limit);
                let read = decoder.read(&mut out[at..end]).unwrap();
                at += read;
                count += 1;
                if at == limit || read == 0 {
                    break;
                }
            }
            assert!(at == data.len() && out[..at] == data);
            assert!(decoder.is_finished() && decoder.position() == packed.len());
            if marked {
                // It stays at the mark.
                assert!(decoder.read(&mut out) == Ok(0));
            }
            assert!(model.decompress(&packed, data.len()).unwrap() == data);
        }
    }
    count
}

fn settings() -> usize {
    let mut count = 0;
    for (order, memory, error) in [
        (0, 1 << 20, Error::Order),
        (MIN_ORDER - 1, 1 << 20, Error::Order),
        (MAX_ORDER + 1, 1 << 20, Error::Order),
        (!0, 1 << 20, Error::Order),
        (6, 0, Error::Memory),
        (6, MIN_MEMORY - 1, Error::Memory),
        (6, MAX_MEMORY + 1, Error::Memory),
        (6, !0, Error::Memory),
    ] {
        assert!(compress(b"data", order, memory) == Err(error));
        assert!(decompress(b"\0data", 1, order, memory) == Err(error));
        count += 1;
    }
    count
}

/// A stream that was cut anywhere is an error, and so are these two sizes. Others that are wrong
/// may not be.
fn cut() -> usize {
    let data = make("text", 1_000);
    let mut model = Model::new(6, 1 << 16).unwrap();
    let packed = model.compress(&data);
    let mut encoder = model.encoder();
    encoder.write(&data);
    let marked = encoder.finish_with_mark();
    for stream in [&packed, &marked] {
        for end in 0..stream.len() {
            assert!(model.decompress(&stream[..end], data.len()) == Err(Error::Truncated));
        }
    }
    let more = model.decompress(&packed, data.len() + 100_000);
    assert!(more == Err(Error::Truncated) || more == Err(Error::Corrupt));
    assert!(model.decompress(&packed, data.len() - 1) == Err(Error::Corrupt));
    packed.len() + marked.len()
}

/// Whatever a stream holds, reading it comes to an end without a panic.
fn damaged() -> usize {
    let mut random = Random::new(3);
    let mut model = Model::new(6, 1 << 14).unwrap();
    let mut out = vec![0; 15_000];
    let mut count = 0;
    for kind in KINDS {
        let packed = model.compress(&make(kind, 10_000));
        for _ in 0..40 {
            let mut bad = packed.clone();
            let at = random.below(bad.len());
            bad[at] ^= 1 << random.below(8);
            if random.below(4) == 0 {
                for byte in &mut bad[at..] {
                    *byte = random.below(256) as u8;
                }
            }
            if let Ok(mut decoder) = model.decoder(&bad) {
                let _ = decoder.read(&mut out);
            }
            count += 1;
        }
    }
    count
}
