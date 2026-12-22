//! `rcmp` — Rattle Compression Suite (RCMP v1) CLI & library wrapper.
//!
//! Usage:
//!   rcmp c [store|lzrc|bwt|cm|auto] < input > output.rcmp
//!   rcmp d < input.rcmp > output
//!   rcmp bench <file> [lzrc|bwt|cm|auto]
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`, CRC32-verified round-trip.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::process;
use std::time::Instant;

use rcmp_core::{
    Error, HEADER_LEN, MODE_BWT, MODE_CM, MODE_LZRC, MODE_STORE, crc32, read_header, write_header,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Store,
    Lzrc,
    Bwt,
    Cm,
    Auto,
}

impl Mode {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "store" | "0" => Some(Mode::Store),
            "lzrc" | "fast" | "1" => Some(Mode::Lzrc),
            "bwt" | "balanced" | "2" => Some(Mode::Bwt),
            "cm" | "max" | "3" => Some(Mode::Cm),
            "auto" => Some(Mode::Auto),
            _ => None,
        }
    }
}

pub fn compress(data: &[u8], mode: Mode) -> Vec<u8> {
    let crc = crc32(data);
    let (chosen_mode, payload) = match mode {
        Mode::Store => (MODE_STORE, data.to_vec()),
        Mode::Lzrc => {
            let p = rcmp_lzrc::compress_payload(data);
            if p.len() < data.len() {
                (MODE_LZRC, p)
            } else {
                (MODE_STORE, data.to_vec())
            }
        }
        Mode::Bwt => {
            let p = rcmp_bwt::compress_payload(data);
            if p.len() < data.len() {
                (MODE_BWT, p)
            } else {
                (MODE_STORE, data.to_vec())
            }
        }
        Mode::Cm => {
            let p = rcmp_cm::compress_payload(data);
            if p.len() < data.len() {
                (MODE_CM, p)
            } else {
                (MODE_STORE, data.to_vec())
            }
        }
        Mode::Auto => {
            let p_lz = rcmp_lzrc::compress_payload(data);
            let p_bwt = rcmp_bwt::compress_payload(data);
            let p_cm = rcmp_cm::compress_payload(data);
            let mut best_mode = MODE_STORE;
            let mut best_payload = data.to_vec();
            for (m, p) in [(MODE_LZRC, p_lz), (MODE_BWT, p_bwt), (MODE_CM, p_cm)] {
                if p.len() < best_payload.len() {
                    best_mode = m;
                    best_payload = p;
                }
            }
            (best_mode, best_payload)
        }
    };

    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    write_header(&mut out, chosen_mode, data.len(), crc);
    out.extend_from_slice(&payload);
    out
}

pub fn decompress(input: &[u8]) -> Result<Vec<u8>, Error> {
    let (hdr, payload) = read_header(input)?;
    let orig_len = hdr.orig_len as usize;
    let out = match hdr.mode {
        MODE_STORE => {
            if payload.len() != orig_len {
                return Err(Error::LengthMismatch {
                    expected: orig_len,
                    actual: payload.len(),
                });
            }
            payload.to_vec()
        }
        MODE_LZRC => rcmp_lzrc::decompress_payload(payload, orig_len)?,
        MODE_BWT => rcmp_bwt::decompress_payload(payload, orig_len)?,
        MODE_CM => rcmp_cm::decompress_payload(payload, orig_len)?,
        other => return Err(Error::UnsupportedMode(other)),
    };
    if out.len() != orig_len {
        return Err(Error::LengthMismatch {
            expected: orig_len,
            actual: out.len(),
        });
    }
    let actual_crc = crc32(&out);
    if actual_crc != hdr.crc {
        return Err(Error::CrcMismatch {
            expected: hdr.crc,
            actual: actual_crc,
        });
    }
    Ok(out)
}

fn run_bench(path: &str, mode: Mode) -> Result<(), String> {
    let raw = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let t0 = Instant::now();
    let comp = compress(&raw, mode);
    let enc_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let dec = decompress(&comp).map_err(|e| format!("decompress: {e}"))?;
    let dec_s = t1.elapsed().as_secs_f64();
    if dec != raw {
        return Err("round-trip byte mismatch".to_string());
    }
    let orig = raw.len();
    let csize = comp.len();
    let pct = 100.0 * (csize as f64) / (orig.max(1) as f64);
    let ratio = (orig as f64) / (csize.max(1) as f64);
    let enc_mbs = (orig as f64 / 1e6) / enc_s.max(1e-9);
    let dec_mbs = (orig as f64 / 1e6) / dec_s.max(1e-9);
    let chosen = comp[5];
    println!(
        "{{\"file\":\"{}\",\"mode\":\"{:?}\",\"chosen_mode_id\":{},\"orig\":{},\"comp\":{},\"pct\":{:.2},\"ratio\":{:.3},\"enc_s\":{:.4},\"dec_s\":{:.4},\"enc_mbs\":{:.2},\"dec_mbs\":{:.2}}}",
        path, mode, chosen, orig, csize, pct, ratio, enc_s, dec_s, enc_mbs, dec_mbs
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:\n  rcmp c [store|lzrc|bwt|cm|auto] < in > out\n  rcmp d < in > out\n  rcmp bench <file> [lzrc|bwt|cm|auto]");
        process::exit(2);
    }
    match args[1].as_str() {
        "c" | "compress" => {
            let mode = if args.len() >= 3 {
                Mode::parse(&args[2]).unwrap_or_else(|| {
                    eprintln!("unknown mode: {}", args[2]);
                    process::exit(2);
                })
            } else {
                Mode::Bwt
            };
            let mut buf = Vec::new();
            if let Err(e) = io::stdin().read_to_end(&mut buf) {
                eprintln!("stdin read error: {e}");
                process::exit(1);
            }
            let out = compress(&buf, mode);
            if let Err(e) = io::stdout().write_all(&out) {
                eprintln!("stdout write error: {e}");
                process::exit(1);
            }
        }
        "d" | "decompress" => {
            let mut buf = Vec::new();
            if let Err(e) = io::stdin().read_to_end(&mut buf) {
                eprintln!("stdin read error: {e}");
                process::exit(1);
            }
            match decompress(&buf) {
                Ok(out) => {
                    if let Err(e) = io::stdout().write_all(&out) {
                        eprintln!("stdout write error: {e}");
                        process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("decompress error: {e}");
                    process::exit(2);
                }
            }
        }
        "bench" => {
            if args.len() < 3 {
                eprintln!("Usage: rcmp bench <file> [lzrc|bwt|cm|auto]");
                process::exit(2);
            }
            let mode = if args.len() >= 4 {
                Mode::parse(&args[3]).unwrap_or_else(|| {
                    eprintln!("unknown mode: {}", args[3]);
                    process::exit(2);
                })
            } else {
                Mode::Bwt
            };
            if let Err(e) = run_bench(&args[2], mode) {
                eprintln!("bench error: {e}");
                process::exit(1);
            }
        }
        other => {
            eprintln!("unknown command: {other}");
            process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_modes_framed_roundtrip_and_corruption_detection() {
        let sample = b"fn compress(x: &[u8]) -> Vec<u8> { /* Rattle verified compression */ }\n".repeat(120);
        for mode in [Mode::Store, Mode::Lzrc, Mode::Bwt, Mode::Cm, Mode::Auto] {
            let encoded = compress(&sample, mode);
            let decoded = decompress(&encoded).unwrap();
            assert_eq!(sample, decoded);
            // Flip a byte in the middle of the payload and in the CRC -> must fail
            let mid = HEADER_LEN + (encoded.len() - HEADER_LEN) / 2;
            let mut bad_payload = encoded.clone();
            bad_payload[mid] ^= 0x55;
            assert!(decompress(&bad_payload).is_err(), "mode {mode:?} missed payload flip");
            let mut bad_crc = encoded.clone();
            bad_crc[14] ^= 0x01;
            assert!(decompress(&bad_crc).is_err(), "mode {mode:?} missed CRC flip");
        }
    }
}
