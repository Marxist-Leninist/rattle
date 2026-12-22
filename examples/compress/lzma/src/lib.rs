#![forbid(unsafe_code)]

pub mod codec;
pub use codec::{compress, decompress};

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::{Command, Stdio};

    fn xz_compress(data: &[u8], level: &str) -> Vec<u8> {
        let mut child = Command::new("xz")
            .args(["--format=lzma", level, "--stdout"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn xz");
        child.stdin.as_mut().unwrap().write_all(data).unwrap();
        let out = child.wait_with_output().expect("wait xz");
        assert!(out.status.success(), "xz compress failed: {:?}", out.stderr);
        out.stdout
    }

    fn xz_decompress(data: &[u8]) -> Vec<u8> {
        let mut child = Command::new("xz")
            .args(["--format=lzma", "--decompress", "--stdout"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn xz");
        child.stdin.as_mut().unwrap().write_all(data).unwrap();
        let out = child.wait_with_output().expect("wait xz");
        assert!(
            out.status.success(),
            "xz decompress failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    }

    fn make_prng_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push((x & 0xFF) as u8);
        }
        v
    }

    #[test]
    fn roundtrip_and_xz_interop_edge_cases() {
        let samples: Vec<Vec<u8>> = vec![
            vec![],
            vec![0],
            vec![b'A'],
            b"hello world".to_vec(),
            vec![b'x'; 10_000],
            (0..4096).map(|i| (i % 251) as u8).collect(),
            make_prng_bytes(16_384, 0xDEAD_BEEF_CAFE_BABE),
        ];
        for (idx, sample) in samples.iter().enumerate() {
            for lvl in [1u8, 6, 9] {
                let enc = compress(sample, lvl);
                let dec = decompress(&enc).expect(&format!("self decode failed idx={idx} lvl={lvl}"));
                assert_eq!(&dec, sample, "self roundtrip mismatch idx={idx} lvl={lvl}");

                let xz_dec = xz_decompress(&enc);
                assert_eq!(&xz_dec, sample, "xz decode of rattle_lzma failed idx={idx} lvl={lvl}");
            }
            // Also verify our decoder decodes xz --format=lzma output (both known-size and unknown-size!)
            let xz_enc = xz_compress(sample, "-6");
            let our_dec = decompress(&xz_enc).expect(&format!("decode xz output failed idx={idx}"));
            assert_eq!(&our_dec, sample, "rattle_lzma decode of xz output failed idx={idx}");
        }
    }

    #[test]
    fn roundtrip_and_xz_interop_source_code() {
        let src = include_bytes!("codec.rs");
        let mut big = Vec::with_capacity(src.len() * 4);
        for i in 0..4 {
            big.extend_from_slice(src);
            big.extend_from_slice(format!("\n// block {}\n", i).as_bytes());
        }
        let enc6 = compress(&big, 6);
        let enc9 = compress(&big, 9);
        let xz6 = xz_compress(&big, "-6");
        assert_eq!(decompress(&enc6).unwrap(), big);
        assert_eq!(decompress(&enc9).unwrap(), big);
        assert_eq!(xz_decompress(&enc6), big);
        assert_eq!(xz_decompress(&enc9), big);
        assert_eq!(decompress(&xz6).unwrap(), big);
        eprintln!(
            "codec.rs x4 ({} bytes): rattle_lzma-6={} ({:.3} bpb), rattle_lzma-9={} ({:.3} bpb), xz-lzma-6={} ({:.3} bpb)",
            big.len(),
            enc6.len(),
            (enc6.len() as f64) * 8.0 / (big.len() as f64),
            enc9.len(),
            (enc9.len() as f64) * 8.0 / (big.len() as f64),
            xz6.len(),
            (xz6.len() as f64) * 8.0 / (big.len() as f64),
        );
    }

    #[test]
    fn rejects_corrupt_streams() {
        assert!(decompress(&[]).is_err());
        assert!(decompress(&[0u8; 17]).is_err());
        let mut bad = compress(b"the quick brown fox jumps over the lazy dog", 6);
        bad[0] = 250; // invalid props
        assert!(decompress(&bad).is_err());
        let mut trunc = compress(&vec![b'A'; 5000], 6);
        // Set unknown size and truncate to ensure no hang
        for i in 5..13 {
            trunc[i] = 0xFF;
        }
        trunc.truncate(20);
        assert!(decompress(&trunc).is_err());
    }
}
