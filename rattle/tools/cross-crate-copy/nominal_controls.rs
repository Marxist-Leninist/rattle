// SPDX-License-Identifier: Apache-2.0
// Appended to nominal_lower.rs by the replay.
pub struct Other;
impl Format for Other {
    type Field = Word;
}

pub struct Owned(pub u64);
impl Format for Owned {
    type Field = Owned;
}

pub fn make_owned(n: u64) -> Packet<Owned> {
    PacketData { field: Owned(n), format: PhantomData }
}

pub fn consume_owned(p: Packet<Owned>) -> u64 {
    p.field.0
}
