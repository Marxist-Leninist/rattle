# Source-line anchor correction

This corrects only line-number references in the frozen frontend retention audit.
The ownership findings and required gates are unchanged. The original Markdown
and JSON remain byte-identical so existing candidate manifests retain their
recorded historical bindings.

Original review Markdown SHA-256:
`421de464a06389e67caf9adade1c971e22c0f2f0413f48b76cc62d589c78fcca`.
Original review JSON SHA-256:
`19b670025c1b29afc9da352f42f158edf38f063f9bee864a90d7218ee175f9ce`.

For exact commit `4dc633f9d4988f1ef8232f0f9603259134395325`, file
`rattle/compiler/proving/prover/src/theorem/checking.rt`, SHA-256
`60a54c3acde38b84b728a98f290f7cce0ef39f773caa14b94f22280788d82378`,
the correct pristine-source anchors are:

| Operation | Correct line or range |
|---|---|
| `prover.check_on(project, pool)` | 47 |
| Error-explanation statements through `claims.explain` | 50–59 |
| Mandatory `claims.check()?` | **62**, rather than 63 |
| Trial branch and return | **63–65**, rather than 64–66 |
| `assembly.assemble(prover, &checked, below)?` | **67**, rather than 68 |
| Successful full return | 68 |

The peer found the off-by-one claim/assembly references; they were confirmed
against the already captured exact Git source. No source edit, build, proof,
test run or runtime change was made for this correction.
