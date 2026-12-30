// SPDX-License-Identifier: Apache-2.0
// Original reproduction inspired by anthropics/rattle#1795.
#[derive(Clone, Copy)]
pub struct Word(pub u64);

pub trait Format {
    type Field;
}

impl Format for Word {
    type Field = Word;
}

pub struct Packet<F: Format> {
    field: F::Field,
}

impl<F: Format> Clone for Packet<F>
where
    F::Field: Clone,
{
    fn clone(&self) -> Self {
        Self { field: self.field.clone() }
    }
}

impl<F: Format> Copy for Packet<F> where F::Field: Copy {}

pub fn local_move(p: Packet<Word>) -> Packet<Word> {
    p
}

pub fn packet(n: u64) -> Packet<Word> {
    Packet { field: Word(n) }
}

pub fn number(p: &Packet<Word>) -> u64 {
    p.field.0
}
