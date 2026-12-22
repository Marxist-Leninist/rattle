// Copyright 2026 Scott / SG Rattle Compression Contributors
// SPDX-License-Identifier: Apache-2.0

//! Shared CLI logic for `rattle-compress` (compiled identically by both `cargo` and `rattle`).

/// Classifies `input` as text-like (`true` -> prefer PPM) or binary (`false` -> prefer LZMA).
pub fn is_text_like(input: &[u8]) -> bool {
    if input.len() < 128 {
        return false;
    }
    let sample_len = if input.len() < 65536 { input.len() } else { 65536 };
    let mut printable = 0usize;
    let mut i = 0usize;
    while i < sample_len {
        let b = input[i];
        if b == 0 {
            return false;
        }
        if b == 9 || b == 10 || b == 13 || (b >= 32 && b <= 126) || b >= 128 {
            printable += 1;
        }
        i += 1;
    }
    printable * 100 >= sample_len * 88
}

/// Compresses `input` with codec `"lzma"`, `"ppm"`, or `"auto"`.
pub fn encode_bytes(input: &[u8], codec: &str, level: u8, order: u8, mem_mb: u8) -> Result<(Vec<u8>, &'static str), String> {
    if codec == "lzma" {
        Ok((rattle_lzma::compress(input, level), "lzma"))
    } else if codec == "ppm" {
        Ok((rattle_ppm::compress(input, order, mem_mb), "ppm"))
    } else if codec == "auto" {
        if is_text_like(input) {
            Ok((rattle_ppm::compress(input, order, mem_mb), "ppm"))
        } else {
            Ok((rattle_lzma::compress(input, level), "lzma"))
        }
    } else {
        Err(format!("unknown codec '{}' (expected lzma, ppm, or auto)", codec))
    }
}

/// Auto-detects `RTPM` (PPM) vs `.lzma` (FORMAT_ALONE) and decompresses `stream`.
pub fn decode_bytes(stream: &[u8]) -> Result<(Vec<u8>, &'static str), String> {
    if stream.len() >= 4
        && stream[0] == b'R'
        && stream[1] == b'T'
        && stream[2] == b'P'
        && stream[3] == b'M'
    {
        let out = rattle_ppm::decompress(stream)?;
        Ok((out, "ppm"))
    } else {
        let out = rattle_lzma::decompress(stream)?;
        Ok((out, "lzma"))
    }
}

fn parse_u8(s: &str, name: &str) -> Result<u8, String> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Err(format!("empty integer for {}", name));
    }
    let mut val: u32 = 0;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < b'0' || b > b'9' {
            return Err(format!("invalid integer '{}' for {}", s, name));
        }
        val = val * 10 + ((b - b'0') as u32);
        if val > 255 {
            return Err(format!("integer '{}' out of u8 range for {}", s, name));
        }
        i += 1;
    }
    Ok(val as u8)
}

fn make_prng(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push((x & 0xFF) as u8);
        i += 1;
    }
    out
}

pub fn run_selftest() -> Result<(), String> {
    let mut samples: Vec<Vec<u8>> = Vec::new();
    samples.push(Vec::new());
    samples.push(vec![0u8]);
    samples.push(vec![b'A']);
    samples.push(b"Rattle compression self-test: pure zero-unsafe LZMA + Order-6 PPM!".to_vec());
    samples.push(vec![b'R'; 12_000]);
    let mut ramp = Vec::with_capacity(4096);
    let mut k = 0usize;
    while k < 4096 {
        ramp.push((k % 251) as u8);
        k += 1;
    }
    samples.push(ramp);
    samples.push(make_prng(8192, 0xCAFE_BABE_1234_5678));

    let mut prose = Vec::new();
    let sentence = b"Prediction by Partial Matching models higher-order byte contexts with symbol exclusion and secondary escape estimation, while LZMA pairs multi-megabyte dictionaries with optimal dynamic-programming match parsing.\n";
    let mut r = 0usize;
    while r < 40 {
        prose.extend_from_slice(sentence);
        r += 1;
    }
    samples.push(prose);

    let mut idx = 0usize;
    while idx < samples.len() {
        let s = &samples[idx];
        let l1 = rattle_lzma::compress(s, 1);
        let d1 = rattle_lzma::decompress(&l1)?;
        if d1 != *s {
            return Err(format!("selftest lzma-1 mismatch on sample {}", idx));
        }
        let l6 = rattle_lzma::compress(s, 6);
        let d6 = rattle_lzma::decompress(&l6)?;
        if d6 != *s {
            return Err(format!("selftest lzma-6 mismatch on sample {}", idx));
        }
        let l9 = rattle_lzma::compress(s, 9);
        let d9 = rattle_lzma::decompress(&l9)?;
        if d9 != *s {
            return Err(format!("selftest lzma-9 mismatch on sample {}", idx));
        }
        let p5 = rattle_ppm::compress(s, 5, 16);
        let dp5 = rattle_ppm::decompress(&p5)?;
        if dp5 != *s {
            return Err(format!("selftest ppm-5 mismatch on sample {}", idx));
        }
        let p6 = rattle_ppm::compress(s, 6, 16);
        let dp6 = rattle_ppm::decompress(&p6)?;
        if dp6 != *s {
            return Err(format!("selftest ppm-6 mismatch on sample {}", idx));
        }
        let (auto_enc, _) = encode_bytes(s, "auto", 6, 6, 16)?;
        let (auto_dec, _) = decode_bytes(&auto_enc)?;
        if auto_dec != *s {
            return Err(format!("selftest auto mismatch on sample {}", idx));
        }
        idx += 1;
    }

    // Corrupt stream rejection checks
    if rattle_lzma::decompress(&[]).is_ok() {
        return Err(String::from("selftest: lzma accepted empty stream"));
    }
    if rattle_ppm::decompress(b"BAD_MAGIC_HEADER_0000").is_ok() {
        return Err(String::from("selftest: ppm accepted invalid magic"));
    }
    let mut bad_ppm = rattle_ppm::compress(b"corrupt payload detection test 1234567890", 5, 8);
    bad_ppm[16] ^= 0xFF;
    if rattle_ppm::decompress(&bad_ppm).is_ok() {
        return Err(String::from("selftest: ppm failed to reject bad crc"));
    }
    Ok(())
}

pub fn print_usage() {
    eprintln!("rattle-compress - pure zero-unsafe LZMA (.lzma) + Order-N PPM compressor");
    eprintln!("Usage:");
    eprintln!("  rattle-compress encode [--codec auto|lzma|ppm] [--level 1..9] [--order 2..8] [--mem 4..64] <in> <out>");
    eprintln!("  rattle-compress decode <in> <out>");
    eprintln!("  rattle-compress bench [--level 6] [--order 6] [--mem 32] <file>...");
    eprintln!("  rattle-compress selftest");
    eprintln!("Use '-' for stdin/stdout on encode and decode.");
}

pub fn run_cli(
    args: &[String],
    read_input: fn(&str) -> Result<Vec<u8>, String>,
    write_output: fn(&str, &[u8]) -> Result<(), String>,
    now_us: fn() -> u64,
) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err(String::from("missing subcommand"));
    }
    let cmd = args[1].as_str();
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        print_usage();
        return Ok(());
    }
    if cmd == "selftest" {
        run_selftest()?;
        println!("SELFTEST OK (lzma levels 1/6/9, ppm orders 5/6, auto, corrupt rejection)");
        return Ok(());
    }
    if cmd == "encode" {
        let mut codec = String::from("auto");
        let mut level: u8 = 6;
        let mut order: u8 = 6;
        let mut mem_mb: u8 = 32;
        let mut positional: Vec<String> = Vec::new();
        let mut i = 2usize;
        while i < args.len() {
            let a = args[i].as_str();
            if a == "--codec" || a == "-c" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--codec requires a value"));
                }
                codec = args[i].clone();
            } else if a == "--level" || a == "-l" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--level requires a value"));
                }
                level = parse_u8(args[i].as_str(), "--level")?;
            } else if a == "--order" || a == "-o" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--order requires a value"));
                }
                order = parse_u8(args[i].as_str(), "--order")?;
            } else if a == "--mem" || a == "-m" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--mem requires a value"));
                }
                mem_mb = parse_u8(args[i].as_str(), "--mem")?;
            } else {
                positional.push(args[i].clone());
            }
            i += 1;
        }
        let in_path = if positional.len() >= 1 { positional[0].as_str() } else { "-" };
        let out_path = if positional.len() >= 2 { positional[1].as_str() } else { "-" };
        let data = read_input(in_path)?;
        let (enc, _chosen) = encode_bytes(&data, codec.as_str(), level, order, mem_mb)?;
        write_output(out_path, &enc)?;
        return Ok(());
    }
    if cmd == "decode" {
        let in_path = if args.len() >= 3 { args[2].as_str() } else { "-" };
        let out_path = if args.len() >= 4 { args[3].as_str() } else { "-" };
        let data = read_input(in_path)?;
        let (dec, _chosen) = decode_bytes(&data)?;
        write_output(out_path, &dec)?;
        return Ok(());
    }
    if cmd == "bench" {
        let mut level: u8 = 6;
        let mut order: u8 = 6;
        let mut mem_mb: u8 = 32;
        let mut codec = String::from("all");
        let mut files: Vec<String> = Vec::new();
        let mut i = 2usize;
        while i < args.len() {
            let a = args[i].as_str();
            if a == "--codec" || a == "-c" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--codec requires a value"));
                }
                codec = args[i].clone();
            } else if a == "--level" || a == "-l" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--level requires a value"));
                }
                level = parse_u8(args[i].as_str(), "--level")?;
            } else if a == "--order" || a == "-o" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--order requires a value"));
                }
                order = parse_u8(args[i].as_str(), "--order")?;
            } else if a == "--mem" || a == "-m" {
                i += 1;
                if i >= args.len() {
                    return Err(String::from("--mem requires a value"));
                }
                mem_mb = parse_u8(args[i].as_str(), "--mem")?;
            } else {
                files.push(args[i].clone());
            }
            i += 1;
        }
        if files.is_empty() {
            return Err(String::from("bench requires at least one input file"));
        }
        let modes: Vec<&str> = if codec == "all" {
            vec!["lzma", "ppm", "auto"]
        } else {
            vec![codec.as_str()]
        };
        let mut fi = 0usize;
        while fi < files.len() {
            let path = files[fi].as_str();
            let raw = read_input(path)?;
            let mut mi = 0usize;
            while mi < modes.len() {
                let m = modes[mi];
                let t0 = now_us();
                let (enc, chosen) = encode_bytes(&raw, m, level, order, mem_mb)?;
                let t1 = now_us();
                let (dec, _) = decode_bytes(&enc)?;
                let t2 = now_us();
                if dec != raw {
                    return Err(format!("round-trip mismatch for {} on {}", m, path));
                }
                let enc_us = if t1 > t0 { t1 - t0 } else { 1 };
                let dec_us = if t2 > t1 { t2 - t1 } else { 1 };
                println!(
                    "{{\"file\":\"{}\",\"mode\":\"{}\",\"chosen\":\"{}\",\"level\":{},\"order\":{},\"mem_mb\":{},\"raw_bytes\":{},\"comp_bytes\":{},\"enc_us\":{},\"dec_us\":{},\"ok\":true}}",
                    path, m, chosen, level, order, mem_mb, raw.len(), enc.len(), enc_us, dec_us
                );
                mi += 1;
            }
            fi += 1;
        }
        return Ok(());
    }

    Err(format!("unknown subcommand '{}'", cmd))
}
