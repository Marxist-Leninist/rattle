// SPDX-License-Identifier: Apache-2.0
// Ported from Ppmd7.c, Ppmd7Dec.c and Ppmd7Enc.c of Igor Pavlov's 7-Zip, which follow Dmitry
// Shkarin's PPMd var.H. All of those are in the public domain.

//! PPMd var.H, the text compressor of 7-Zip's PPMd method, in safe Rust.
//!
//! It predicts each byte from what followed the last few before, which suits text. The stream is
//! the one that 7-Zip writes and reads: this library's output unpacks there, and the other way
//! round.
//!
//! ```
//! let text = b"she sells sea shells by the sea shore";
//! let packed = ppmd::compress(text, 6, 1 << 24).unwrap();
//! assert_eq!(ppmd::decompress(&packed, text.len(), 6, 1 << 24).unwrap(), text);
//! ```
//!
//! A stream doesn't say how long it is, or with which order and memory it was written. The caller
//! has to keep those three numbers beside it.
//!
//! For many streams, or for one in parts, see [`Model`].

#![forbid(unsafe_code)]

mod decode;
mod encode;
mod model;

pub use decode::Decoder;
pub use encode::Encoder;
pub use model::Model;

/// The least and the most bytes of context to predict from.
pub const MIN_ORDER: u32 = 2;
pub const MAX_ORDER: u32 = 64;

/// The least and the most memory for the model, in bytes as the format counts them.
pub const MIN_MEMORY: u32 = 1 << 11;
pub const MAX_MEMORY: u32 = model::MOST_MEMORY;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The order isn't from `MIN_ORDER` to `MAX_ORDER`.
    Order,
    /// The memory isn't from `MIN_MEMORY` to `MAX_MEMORY`.
    Memory,
    /// The stream ended too early.
    Truncated,
    /// No encoder writes such a stream.
    Corrupt,
}

fn check(order: u32, memory: u32) -> Result<(), Error> {
    if !(MIN_ORDER..=MAX_ORDER).contains(&order) {
        Err(Error::Order)
    } else if !(MIN_MEMORY..=MAX_MEMORY).contains(&memory) {
        Err(Error::Memory)
    } else {
        Ok(())
    }
}

/// Compresses `data` into one stream.
pub fn compress(data: &[u8], order: u32, memory: u32) -> Result<Vec<u8>, Error> {
    Ok(Model::new(order, memory)?.compress(data))
}

/// Gives back the `size` bytes that `packed` stands for.
pub fn decompress(packed: &[u8], size: usize, order: u32, memory: u32) -> Result<Vec<u8>, Error> {
    Model::new(order, memory)?.decompress(packed, size)
}

/// How many bytes `decompress` asks for at first.
const START: usize = 1 << 16;

impl Model {
    /// Compresses `data` into one stream.
    pub fn compress(&mut self, data: &[u8]) -> Vec<u8> {
        let mut encoder = self.encoder();
        encoder.write(data);
        encoder.finish()
    }

    /// Gives back the `size` bytes that `packed` stands for.
    pub fn decompress(&mut self, packed: &[u8], size: usize) -> Result<Vec<u8>, Error> {
        let mut decoder = self.decoder(packed)?;
        let mut out = Vec::new();
        // A wrong `size` is no reason to ask for more memory than the stream can fill.
        while out.len() < size {
            let done = out.len();
            let part = (size - done).min(done.max(START));
            out.resize(done + part, 0);
            if decoder.read(&mut out[done..])? < part {
                return Err(Error::Truncated);
            }
        }
        if !decoder.is_finished() {
            return Err(Error::Corrupt);
        }
        Ok(out)
    }

    /// Starts to write a stream.
    pub fn encoder(&mut self) -> Encoder<'_> {
        Encoder::new(self)
    }

    /// Starts to read a stream. It has to be one that was written with the same order and memory.
    pub fn decoder<'a>(&'a mut self, packed: &'a [u8]) -> Result<Decoder<'a>, Error> {
        Decoder::new(self, packed)
    }
}
