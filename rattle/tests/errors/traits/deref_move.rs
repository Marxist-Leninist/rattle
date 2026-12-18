// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! The compiler may leave out calls of the other traits' methods for a type that has `DerefMove`.

use std::ops::{Deref, DerefMove};

trait Counts {
    fn count(&self) -> u32;
}

impl Deref for &dyn Counts {
    type Target = u32;

    fn deref(&self) -> &u32 {
        &7
    }
}

impl DerefMove for &dyn Counts {
    fn deref_move(self) -> u32 {
        7
    }
}
