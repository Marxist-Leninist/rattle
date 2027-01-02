// SPDX-License-Identifier: Apache-2.0
use bitpack::{join,join_arithmetic,join_u64,join_u32,join_words};
fn main() {
    for low in 0..256usize {
        for high in 0..256usize {
            let expected = low + 256 * high;
            assert_eq!(join(low as u8, high as u8),expected);
            assert_eq!(join_arithmetic(low as u8, high as u8),expected);
            assert_eq!(join_u64(low as u8, high as u8),expected as u64);
            assert_eq!(join_u32(low as u8, high as u8),expected as u32);
        }
    }
    let words = [0u16,1,127,128,255,256,32767,32768,65534,65535,0x5555,0xaaaa];
    for low in 0..12usize {
        for high in 0..12usize {
            let a = words[low];
            let b = words[high];
            assert_eq!(join_words(a,b), a as u64 + (b as u64) * 65536);
        }
    }
    println!("65536 byte pairs, 144 word pairs, 262288 equality checks passed");
}
