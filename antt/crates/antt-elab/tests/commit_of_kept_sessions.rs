// Copyright 2026 Open Rattle contributors
// SPDX-License-Identifier: Apache-2.0

//! A session that is kept alive commits what it uses, not what it might use. Windows charges memory against the system's
//! commit limit when it is committed, touched or not, so a session that committed 160 MiB for a file that computes nothing
//! (the judge's heap, stack, code and tables, committed whole) made a test that keeps a hundred of them need more commit than a
//! machine has, while its working set was small. On Linux an untouched page costs nothing, so the test is for Windows alone.
//! It is a test of its own, in a process of its own: the number it reads is the whole process's.
#![cfg(windows)]

use antt_elab::session::{CheckOptions, check_file_with};

/// The sessions that are kept at once.
const KEPT: u64 = 12;
/// What a kept session may commit: 40 % of the 157 MiB one cost while the judge's memory was committed whole, and 30 % above the
/// 49 MiB one costs now (its term store and the values crate's growth still commit a few tens of MiB).
const MOST_EACH: u64 = 64 << 20;

#[test]
fn kept_sessions_commit_what_they_use() {
    let text = "data Bool : Type 0 where\n  false true : Bool\n\nnot : Bool -> Bool\nnot false = true\nnot true = false\n";
    antt_terms::with_large_stack(move |stack| {
        // (one first, so that what a process makes once is not counted, and given back, so that the count starts level)
        let first = check_file_with(text, CheckOptions::on(stack));
        assert!(first.decls.len() >= 2);
        drop(first);
        let before = antt_process_sys::committed_bytes().expect("the process's memory");
        let kept: Vec<_> = (0..KEPT)
            .map(|_| check_file_with(text, CheckOptions::on(stack)))
            .collect();
        let after = antt_process_sys::committed_bytes().expect("the process's memory");
        let each = after.saturating_sub(before) / KEPT;
        eprintln!(
            "{KEPT} kept sessions committed {} KiB, {} KiB each",
            (after - before) >> 10,
            each >> 10
        );
        assert!(
            each <= MOST_EACH,
            "{KEPT} kept sessions committed {} MiB, {} MiB each: more than {} MiB",
            (after - before) >> 20,
            each >> 20,
            MOST_EACH >> 20
        );
        assert!(kept.iter().all(|c| c.decls.len() >= 2));
    });
}
