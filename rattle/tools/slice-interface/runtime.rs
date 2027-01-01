// SPDX-License-Identifier: Apache-2.0
use sliceref::{count, first_or_zero};
fn main() {
    let data = [4294967295u32, 0, 7, 42, 1, 19, 65535, 2];
    let empty: &[u32] = &[];
    assert_eq!(count(empty), 0);
    assert_eq!(first_or_zero(empty), 0);
    for start in 0..8 {
        for end in start+1..=8 {
            let part = &data[start..end];
            assert_eq!(count(part), end-start);
            assert_eq!(first_or_zero(part), data[start]);
        }
    }
    let empty_tail = &data[8..8];
    assert_eq!(count(empty_tail), 0);
    assert_eq!(first_or_zero(empty_tail), 0);
    println!("38 slices, 76 equality checks passed");
}
