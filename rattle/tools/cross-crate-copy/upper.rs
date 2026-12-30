// SPDX-License-Identifier: Apache-2.0
use lower::{Packet, Word};

pub fn transfer(p: Packet<Word>) -> Packet<Word> {
    p
}

pub fn borrowed(p: &Packet<Word>) -> &Packet<Word> {
    p
}
