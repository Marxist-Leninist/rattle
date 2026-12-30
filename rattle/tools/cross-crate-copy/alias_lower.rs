// SPDX-License-Identifier: Apache-2.0
// Represent the field by a direct type parameter; keep Format unconstrained.
#[derive(Clone, Copy)]
pub struct Word(pub u64);

pub trait Format {
    type Field;
}

impl Format for Word {
    type Field = Word;
}

#[derive(Clone, Copy)]
pub struct PacketData<P> {
    field: P,
}

pub type Packet<F> = PacketData<<F as Format>::Field>;

pub fn local_move(p: Packet<Word>) -> Packet<Word> {
    p
}

pub fn packet(n: u64) -> Packet<Word> {
    PacketData { field: Word(n) }
}

pub fn number(p: &Packet<Word>) -> u64 {
    p.field.0
}
