// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! `grind` and `grind_qf` tell distinct character and text literals apart (anthropics/rattle#163,
//! openrattleorg/rattle#93), while leaving equal literals and arbitrary symbolic strings unprovable.

use antt_elab::session::{CheckOptions, Status, check_file_with};

const PRELUDE: &str = r#"from Prim.Native.Nat use ℕ, zero, suc
from Prim.Native.Char use Char, char
from Prim.Native.String use String, [], ◌∷◌

infix 4 ◌≡◌
abbrev ◌≡◌ {ℓ} : {A : Type ℓ} → A → A → Type ℓ
◌≡◌ {A = A} a b = (i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]

infix 4 ◌≢◌
abbrev ◌≢◌ {ℓ} : {A : Type ℓ} → A → A → Type ℓ
◌≢◌ a b = a ≡ b → ⊥
"#;

fn check(body: &str) -> Vec<(String, Status, String)> {
    let src = format!("{PRELUDE}\n{body}");
    antt_terms::with_large_stack(move |stack| {
        let natives =
            antt_terms::native::NativeRegistry::new(antt_native::ALL).select("nat,char,string");
        let options = CheckOptions {
            natives: natives.expect("nat, char and string are offered"),
            ..CheckOptions::on(stack)
        };
        let checked = check_file_with(&src, options);
        checked
            .decls
            .iter()
            .map(|d| {
                let err = d
                    .errors
                    .first()
                    .map(|e| e.message.finding())
                    .unwrap_or_default();
                (d.name.clone(), d.status, err)
            })
            .collect()
    })
}

#[test]
fn grind_and_grind_qf_distinguish_distinct_text_and_char_literals() {
    let results = check(
        r#"
apart_cc : ◌≢◌ {A = String} "commit" "push"
apart_cc h = absurd (cc h)

apart_grind_qf : ◌≢◌ {A = String} "commit" "push"
apart_grind_qf h = absurd (grind_qf h)

apart_grind : ◌≢◌ {A = String} "commit" "push"
apart_grind h = absurd (grind h)

one_cc : (s : String) → s ≡ "commit" → s ≢ "push"
one_cc s p q = absurd (cc (p, q))

one_grind_qf : (s : String) → s ≡ "commit" → s ≢ "push"
one_grind_qf s p q = absurd (grind_qf (p, q))

one_grind : (s : String) → s ≡ "commit" → s ≢ "push"
one_grind s p q = absurd (grind (p, q))

empty_vs_nonempty_qf : ◌≢◌ {A = String} "" "a"
empty_vs_nonempty_qf h = absurd (grind_qf h)

nonempty_vs_empty_qf : ◌≢◌ {A = String} "a" ""
nonempty_vs_empty_qf h = absurd (grind_qf h)

shared_prefix_qf : ◌≢◌ {A = String} "prefix1" "prefix2"
shared_prefix_qf h = absurd (grind_qf h)

char_apart_qf : ◌≢◌ {A = Char} "a" "b"
char_apart_qf h = absurd (grind_qf h)

two_vars_qf : (a b : String) → a ≡ "commit" → b ≡ "push" → a ≢ b
two_vars_qf a b p q r = absurd (grind_qf (p, q, r))
"#,
    );
    for name in [
        "apart_cc",
        "apart_grind_qf",
        "apart_grind",
        "one_cc",
        "one_grind_qf",
        "one_grind",
        "empty_vs_nonempty_qf",
        "nonempty_vs_empty_qf",
        "shared_prefix_qf",
        "char_apart_qf",
        "two_vars_qf",
    ] {
        let (_, status, err) = results
            .iter()
            .find(|(n, _, _)| n == name)
            .unwrap_or_else(|| panic!("no verdict for {name}"));
        assert_eq!(*status, Status::Admitted, "{name} refused: {err}");
    }
}

#[test]
fn equal_literals_and_arbitrary_strings_remain_unprovable() {
    let results = check(
        r#"
same_lit_refused : ◌≢◌ {A = String} "commit" "commit"
same_lit_refused h = absurd (grind_qf h)

same_var_refused : (s : String) → s ≡ "commit" → s ≢ "commit"
same_var_refused s p q = absurd (grind_qf (p, q))

symbolic_refused : (s t : String) → s ≢ t
symbolic_refused s t h = absurd (grind_qf h)

same_char_refused : ◌≢◌ {A = Char} "a" "a"
same_char_refused h = absurd (grind_qf h)
"#,
    );
    for name in [
        "same_lit_refused",
        "same_var_refused",
        "symbolic_refused",
        "same_char_refused",
    ] {
        let (_, status, _) = results
            .iter()
            .find(|(n, _, _)| n == name)
            .unwrap_or_else(|| panic!("no verdict for {name}"));
        assert_ne!(*status, Status::Admitted, "{name} should remain unprovable");
    }
}
