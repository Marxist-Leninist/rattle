- Start date: 2026-12-19
- RFC PR: #58
- Status: accepted
- Tracking issue: #56

# Summary

A UI library for Rattle, of our own design. You write components as functions, keep state in signals, and one renderer interface targets the web, desktop and mobile. What Rattle adds is proof. The pure core is proved: the virtual-DOM diff, HTML escaping for server rendering, and the app's own state updates. Only the calls into the browser or OS stay trusted.

# Motivation

Rust shows that a systems language can also be a good front-end language. Rust's UI libraries let one codebase run in the browser, on the desktop and on phones. Rattle has nothing like that, so anyone who wants a UI over proved code has to switch languages at the boundary.

A UI is also where proof pays off in unexpected ways:

| Bug class | What a proof rules out |
|---|---|
| The screen shows something other than the state | The diff is proved: applying `diff(old, new)` to `old` gives exactly `new` |
| Cross-site scripting in server-rendered HTML | Text is proved escaped: no text node can open a tag or an attribute |
| A state update that breaks an invariant (a negative balance, a cart with a removed item) | Each update's `ensures` keeps the invariant, and the crate is `#![total]`, so it can't panic either |
| A crash from a missing case in an event handler | Matches are total, so there is no unhandled event |

# Guide-level explanation

A counter, written as it would look once this is done. Until markup syntax exists (see Unresolved questions), elements are built with ordinary functions.

```rattle
use ui::{Element, Signal, div, button, text, on_click};

struct Count { n: u32 }

// The proved part: a pure update with a contract.
fn step(c: Count, by: u32) -> Count
    requires { c.n + by ≤ 1000 }
    ensures  { result.n = c.n + by ∧ result.n ≤ 1000 }
{
    Count { n: c.n + by }
}

// The UI part: a component is a function from props to an Element.
fn counter(count: Signal<Count>) -> Element {
    div([
        text(count.get().n.to_string()),
        button([text("+1")])
            .on(on_click(move |_| count.update(|c| step(c, 1)))),
    ])
}

fn main() {
    ui::launch(counter);   // the renderer comes from the build target
}
```

| Common idea in Rust UI libraries | Rattle version |
|---|---|
| Components are functions | Same; props are a struct, checked at compile time |
| HTML-like markup macros | Builder functions first; markup syntax in a later RFC |
| Signals and hooks | `Signal<T>` with `get`, `set` and `update`; an update takes a pure function, which can carry a contract |
| Virtual DOM and diffing | Same design, with the diff proved correct |
| One app on web, desktop and mobile | A `Renderer` interface; each target supplies one |
| Server-side rendering | `render_to_string`, with escaping proved |
| A dev server with hot reload | A dev server in `tools/`; hot reload of markup only, since code changes need a rebuild |

# Reference-level explanation

## Layers

| Layer | Status in Rattle | Proved? |
|---|---|---|
| `ui-core`: element tree, keys, diff, patch list, escaping | Pure Rattle, can start now on x86 Linux | Yes, the main deliverable |
| `ui-state`: signals, subscriptions, scheduling | Pure Rattle | The update order and that no subscriber is skipped |
| `ui-ssr`: tree to HTML string | Pure Rattle | Escaping and well-nested output |
| `ui-web`: patches to DOM calls | Needs browser wasm (#20) and JS imports | No: each DOM call is an assumption |
| `ui-desktop`, `ui-mobile`: a webview host | Needs #15, #16, #19 | No: the webview is trusted |

## The theorems

1. **Diff is exact.** For all trees `a` and `b`, `apply(a, diff(a, b)) = b`.
2. **Keyed lists keep identity.** A child whose key is in both `a` and `b` is moved, never recreated, so focus and input state survive.
3. **Escaping.** For every text node `t`, `parse_html(render(t))` is the single text node `t`.
4. **Totality.** `ui-core` and `ui-ssr` are `#![total]`: no panic, and termination is proved.

A renderer is trusted to do what each patch says. That is one small, testable function per patch kind, not a whole framework.

## Plan in reviewable steps

1. `ui-core` element tree and `render_to_string` with theorem 3, on x86 Linux. This needs no new target.
2. Diff and patch with theorems 1 and 2, plus property tests against a naive full re-render.
3. `ui-state` signals.
4. Once #20 lands: `ui-web`, plus a demo page in `site/` that runs a proved counter.
5. Webview hosts for desktop and mobile as those targets land.

# Soundness and the trusted base

Nothing here changes AnTT or the kernel. The browser, the webview, the JavaScript glue and the renderer's patch functions are trusted, and the threat model must list them when `ui-web` lands. Proofs about `ui-core` say nothing about what the browser does with a correct patch list, so any claim must stop at "the patches are right".

# Drawbacks

- A UI library is a lot of code to keep up, and the main users need the wasm target, which doesn't exist yet.
- Without markup syntax, building elements with functions is wordy; markup macros are what make UI code pleasant to read.
- Proved logic doesn't prevent a confusing UI.

# Alternatives

- **Do nothing.** Write the UI in TypeScript and call proved Rattle compiled to wasm. That works once #20 lands, and it is the right first demo either way. It just leaves the diff and the escaping unproved.
- **Bind to an existing framework.** Wrapping a JavaScript framework puts all of its rendering in the trusted base.
- **Immediate-mode UI.** It's simpler, with no diff, but it fits the browser DOM badly and offers less to prove.

# Prior art

| Project | Takeaway |
|---|---|
| Virtual-DOM UI libraries (Rust) | Components plus signals plus a virtual DOM, with renderers for web, desktop, mobile and SSR. The general model this RFC follows |
| Signal-based UI libraries (Rust) | Fine-grained signals without a virtual DOM; worth comparing once `ui-state` exists |
| Message-based UI libraries (Rust) | A message-and-update design that is easy to reason about |
| Functional UI languages | Pure `update : Msg → Model → Model`, the shape of the proved state layer here |
| wasm-bindgen (Rust) | How Rust calls the DOM; the model for `ui-web`'s imports |
| Verified HTML sanitizers in Coq and F\* | Precedent for theorem 3 |

# Unresolved questions

- Markup syntax: a macro system, a built-in form, or a separate template file? This needs its own RFC.
- Virtual DOM or fine-grained signals? This RFC picks a virtual DOM because the diff gives a clean theorem.
- Should closures capture signals, as above, or should events be messages, as in Elm? Messages are easier to prove.


# Location

The library lives in the fork-owned `stack/ui/` (first the top-level `ui/`), one crate per layer beside it such as `stack/ui-state/`, not under `rattle/library/`. That folder is upstream's and part of the trusted base, so every UI commit there would need a soundness argument and edits to upstream build files.

# Revisions

- 2026-12-19: first draft.
- 2026-12-19: accepted; the library lives in `ui/`.
- 2026-12-20: moved to `stack/ui/`, with `stack/ui-state/` beside it, so the front end, back end and cloud crates share one folder.
