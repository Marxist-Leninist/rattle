// SPDX-License-Identifier: Apache-2.0

//! Packs and reads what another program sends, until that ends.
//!
//! A request is six numbers and some data: what to do, the order, the memory, a step, a size, and
//! the length of the data. The answer is two numbers, a code and a length, and that much data. Each
//! number has four bytes, and the lowest comes first.

use ppmd::{Error, Model};
use std::io::{self, Read, Write};

/// Packs the data, in steps, or in one if the step is 0. An end mark follows if the size isn't 0.
const PACK: u32 = 0;
/// Reads up to the size from a stream, in steps.
const READ: u32 = 1;

// Why reading stopped.
const FULL: u32 = 0;
const FINISHED: u32 = 1;
const MARK: u32 = 2;

pub fn serve() {
    let (mut input, mut output) = (io::stdin().lock(), io::stdout().lock());
    // Some requests find a model that has seen others, which makes no difference.
    let mut last: Option<(u32, u32, Model)> = None;
    loop {
        let mut head = [0; 24];
        if input.read_exact(&mut head).is_err() {
            return;
        }
        let number =
            |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        let (order, memory) = (number(4), number(8));
        let mut data = vec![0; number(20) as usize];
        input.read_exact(&mut data).unwrap();
        let (code, out) = match last.take() {
            Some((o, m, model)) if o == order && m == memory => {
                let model = &mut last.insert((o, m, model)).2;
                answer(
                    model,
                    number(0),
                    number(12) as usize,
                    number(16) as usize,
                    &data,
                )
            }
            _ => match Model::new(order, memory) {
                Ok(model) => {
                    let model = &mut last.insert((order, memory, model)).2;
                    answer(
                        model,
                        number(0),
                        number(12) as usize,
                        number(16) as usize,
                        &data,
                    )
                }
                Err(error) => (code(error), Vec::new()),
            },
        };
        output.write_all(&code.to_le_bytes()).unwrap();
        output.write_all(&(out.len() as u32).to_le_bytes()).unwrap();
        output.write_all(&out).unwrap();
        output.flush().unwrap();
    }
}

fn answer(model: &mut Model, what: u32, step: usize, size: usize, data: &[u8]) -> (u32, Vec<u8>) {
    match what {
        PACK if step == 0 => (0, model.compress(data)),
        PACK => {
            let mut encoder = model.encoder();
            let mut out = Vec::new();
            for part in data.chunks(step) {
                encoder.write(part);
                out.append(&mut encoder.take());
            }
            out.append(&mut if size != 0 {
                encoder.finish_with_mark()
            } else {
                encoder.finish()
            });
            (0, out)
        }
        READ => {
            let mut decoder = match model.decoder(data) {
                Ok(decoder) => decoder,
                Err(error) => return (code(error), Vec::new()),
            };
            let mut out = vec![0; size];
            let mut at = 0;
            while at < size {
                let end = size.min(at + step);
                match decoder.read(&mut out[at..end]) {
                    Ok(count) => {
                        at += count;
                        if at < end {
                            out.truncate(at);
                            return (MARK, out);
                        }
                    }
                    Err(error) => {
                        out.truncate(at);
                        return (code(error), out);
                    }
                }
            }
            (
                if decoder.is_finished() {
                    FINISHED
                } else {
                    FULL
                },
                out,
            )
        }
        _ => panic!("no such request"),
    }
}

fn code(error: Error) -> u32 {
    match error {
        Error::Order => 10,
        Error::Memory => 11,
        Error::Truncated => 12,
        Error::Corrupt => 13,
        Error::Room => 14,
    }
}
