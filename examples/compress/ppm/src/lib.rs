#![forbid(unsafe_code)]

pub mod codec;
pub use codec::{compress, decompress};

#[cfg(test)]
mod tests {
    use super::*;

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
    fn roundtrip_edge_cases() {
        let samples: Vec<Vec<u8>> = vec![
            vec![],
            vec![0],
            vec![b'Z'],
            b"hello world! hello world! hello world!".to_vec(),
            vec![b'A'; 10_000],
            (0..8192).map(|i| (i % 251) as u8).collect(),
            make_prng_bytes(16_384, 0x1234_5678_9ABC_DEF0),
        ];
        for (idx, sample) in samples.iter().enumerate() {
            for order in [2u8, 5, 6] {
                let enc = compress(sample, order, 16);
                let dec = decompress(&enc).expect(&format!("decode failed idx={idx} order={order}"));
                assert_eq!(&dec, sample, "mismatch idx={idx} order={order}");
            }
        }
    }

    #[test]
    fn roundtrip_source_code_and_arena_restart() {
        let src = include_bytes!("codec.rs");
        let enc5 = compress(src, 5, 32);
        let enc6 = compress(src, 6, 32);
        assert_eq!(decompress(&enc5).unwrap(), src);
        assert_eq!(decompress(&enc6).unwrap(), src);
        eprintln!(
            "ppm codec.rs ({} bytes): order5={} ({:.3} bpb), order6={} ({:.3} bpb)",
            src.len(),
            enc5.len(),
            (enc5.len() as f64) * 8.0 / (src.len() as f64),
            enc6.len(),
            (enc6.len() as f64) * 8.0 / (src.len() as f64),
        );

        // Stress arena restart with tiny 4 MiB budget on ~400 KB pseudo-text
        let mut big = Vec::with_capacity(src.len() * 16);
        for i in 0..16 {
            big.extend_from_slice(src);
            big.extend_from_slice(format!("\n// section {} {}\n", i, i * 37).as_bytes());
        }
        let enc_small_mem = compress(&big, 6, 4);
        assert_eq!(decompress(&enc_small_mem).unwrap(), big);
    }

    #[test]
    fn rejects_corrupt_streams() {
        assert!(decompress(&[]).is_err());
        assert!(decompress(b"NOT_RTPM_HEADER_AT_ALL").is_err());
        let mut enc = compress(b"The quick brown fox jumps over the lazy dog 1234567890", 5, 16);
        // Flip an active payload byte -> CRC or range check must catch it
        enc[22] ^= 0x55;
        assert!(decompress(&enc).is_err());
        // Flip a header CRC byte -> CRC check must catch it
        let mut enc_crc = compress(b"The quick brown fox jumps over the lazy dog 1234567890", 5, 16);
        enc_crc[16] ^= 0x01;
        assert!(decompress(&enc_crc).is_err());
        // Truncate stream
        let mut enc2 = compress(&vec![b'B'; 4000], 5, 16);
        enc2.truncate(22);
        assert!(decompress(&enc2).is_err());
    }
}
