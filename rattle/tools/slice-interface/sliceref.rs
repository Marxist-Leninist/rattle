// SPDX-License-Identifier: Apache-2.0
// Rust-dialect interface-only control for the report.
pub fn first_or_zero(xs: &[u32]) -> u32 {
    match xs.first() { Some(v) => *v, None => 0 }
}
