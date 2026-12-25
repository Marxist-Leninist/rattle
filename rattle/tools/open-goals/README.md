# Open-goal diagnostic JSON helper (experimental)
[Upstream issue 1746](https://github.com/anthropics/rattle/issues/1746) describes
two proof diagnostic headers and how a source excerpt can interrupt a naive
indentation-based parser. This opt-in Python 3.9+ standard-library tool
extracts the function, complete goal name, goal line (when present), claim,
diagnostic source location, and diagnostic kind. It leaves goal names intact,
including prefixes and position-based numbering. It does not change compiler
code, theorem semantics, or promise stable goal identifiers.

Run against stderr from the pinned Rattle compiler:
```sh
python3 rattle/tools/open-goals/open_goals.py theorem.stderr
python3 rattle/tools/open-goals/open_goals.py theorem.stderr \
  --expect ring-push returns-then-len-eq8-clause-full \
  --expect ring-push prove-2
```
The latter example checks an exact multiset of full function/goal pairs, not
a suffix match. Capture and check the compiler exit separately; a parser exit
of zero means recognized **open goals**, not proof success. Exit 2 covers
missing/truncated or incompatible report format, unrelated errors, empty
reports, decoding/size problems or a mismatched expectation. It emits JSON
even on such failures. Report status "complete_open_goals" means the known
text grammar and error count were matched, not that the input is authentic
or that every compiler behavior is understood. It is not a replacement for
the verifier. Input is raw UTF-8 compiler stderr, not interleaved Bazel or
colored/ANSI logs. No code executes other than this local text parser.

## Validation
```sh
cd rattle/tools/open-goals
python3 -m unittest -v test_open_goals.py
```
Source-derived synthetic fixtures cover both current printer headers,
column-zero source snippets, Unicode, absent source/goal line, CRLF, multiple
diagnostics, malformed/truncated report, unrelated errors and exact name
matching. 22/22 tests on Python 3.12.16. The native Rattle compiler was not
rerun; no new theorem is claimed. Pinned upstream 3237c1496bb7566637d2bacf51c67d8c984d4e56:
- `rattle/compiler/cli/rattle/src/sources.rt` diagnostic headers and indentation
- `rattle/compiler/cli/src/render.rt` error count and source excerpt
- `rattle/compiler/proving/proof-terms/src/terms/text.rt` printed goal grammar
- `rattle/tests/prover/refusals.sh` checked diagnostic substrings

Contract-strength mutation tests should assert the expected compiler failure
and the exact output pair independently. A passing body proof by itself
does not imply that a weakened contract has been caught.
