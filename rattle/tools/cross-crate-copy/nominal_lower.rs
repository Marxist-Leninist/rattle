// SPDX-License-Identifier: Apache-2.0
// Keep the format parameter in the identity of the storage type.
use core::marker::PhantomData;

#[derive(Clone, Copy)]
pub struct Word(pub u64);

pub trait Format {
    type Field;
}

impl Format for Word {
    type Field = Word;
}

pub struct PacketData<F, P> {
    field: P,
    format: PhantomData<F>,
}

impl<F, P: Clone> Clone for PacketData<F, P> {
    fn clone(&self) -> Self {
        Self { field: self.field.clone(), format: PhantomData }
    }
}

impl<F, P: Copy> Copy for PacketData<F, P> {}

pub type Packet<F> = PacketData<F, <F as Format>::Field>;

pub fn local_move(p: Packet<Word>) -> Packet<Word> {
    p
}

pub fn packet(n: u64) -> Packet<Word> {
    PacketData { field: Word(n), format: PhantomData }
}

pub fn number(p: &Packet<Word>) -> u64 {
    p.field.0
}
