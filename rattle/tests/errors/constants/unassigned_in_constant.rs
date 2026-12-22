// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! A constant is computed once, whatever its impl's or its trait's parameters are. So it can't measure an
//! `async` block that has a variable of such a type, even if nothing assigns the variable.

use std::future::ready;

trait Measured: Sized {
    const SIZE: usize = size_of_val(&async {
        let unassigned: Self;
        ready(()).await;
    });
}

struct Held<T>(T);

impl<T> Held<T> {
    const SIZE: usize = size_of_val(&async {
        let unassigned: T;
        ready(()).await;
    });
}
