// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! What checks a `const` block sees a closure without its function's type parameters, as if those had no
//! size. So it can miss that the block allocates, and the elements of an array would share that.

use std::fmt::Debug;

fn shares_a_buffer<T: Debug>(a: T, b: T) -> (String, String) {
    let [mut first, mut second] = [const { Vec::with_capacity(1) }; 2];
    let mut is_first = true;
    for value in [a, b] {
        let show = move || format!("{:?}", value);
        if is_first {
            first.push(show);
        } else {
            second.push(show);
        }
        is_first = false;
    }
    (first[0](), second[0]())
}

// These are accepted.

fn of_plain_closures<T>(value: T) -> (u8, T) {
    let [mut first, mut second] = [const { Vec::new() }; 2];
    for number in [1u8, 2] {
        let closure = move || number;
        if number == 1 {
            first.push(closure);
        } else {
            second.push(closure);
        }
    }
    (first[0]() + second[0](), value)
}

fn with_no_call<T>(a: T, b: T) -> usize {
    let mut slots = [const { None }; 2];
    for (index, value) in [a, b].into_iter().enumerate() {
        slots[index] = Some(move || drop(value));
    }
    slots.into_iter().flatten().count()
}
