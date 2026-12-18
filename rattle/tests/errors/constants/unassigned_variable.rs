// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! An `async` block's size depends on each of its variables, even one that nothing assigns. So a constant
//! whose type names the block has no single layout, and no static holds it.

use std::future::ready;
use std::marker::PhantomData;

fn second<F>(pair: &'static (Option<F>, u64), _: &F) -> u64 {
    pair.1
}

fn beside_a_block<T>() -> u64 {
    let block = async {
        let unassigned: T;
        ready(()).await;
    };
    second(&(None, 1), &block)
}

const fn measure<F>() -> (usize, PhantomData<F>) {
    (size_of::<F>(), PhantomData)
}

fn first<F>(measured: &'static (usize, PhantomData<F>), _: &F) -> usize {
    measured.0
}

fn size_of_block<T>() -> usize {
    let block = async {
        let unassigned: T;
        ready(()).await;
    };
    first(&const { measure() }, &block)
}

// This one is accepted.

fn beside_a_plain_block<T>() -> u64 {
    let block = async {
        let unassigned: u64;
        ready(()).await;
    };
    second(&(None, 1), &block)
}
