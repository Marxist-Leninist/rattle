// SPDX-License-Identifier: Apache-2.0
use lower::{number, packet, local_move};
use upper::{borrowed, transfer};

fn main() {
    let values = [0u64, 1, 7, 1024, 0x8000_0000_0000_0000, u64::MAX];
    for n in values {
        let p = packet(n);
        let t = transfer(p);
        // Value semantics and private representation stay intact.
        assert_eq!(number(&p), n);
        assert_eq!(number(&t), n);
        assert_eq!(number(borrowed(&p)), n);
        assert_eq!(number(&local_move(p)), n);
    }
    println!("six boundary values, 24 equality checks passed");
}
