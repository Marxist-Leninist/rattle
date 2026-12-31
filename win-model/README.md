# win-model

Models of what a program may do on Windows, written in Lean and AnTT. They are the Windows counterpart of [`x86-model`](../x86-model/README.md), which models Linux. The [Windows function checker](proof/README.md) uses these models for named regions of x86-64 executables. Nothing proves that a release of Windows matches them. The compiler still has no whole-program Windows verdict.

| Folder | Contents |
|---|---|
| [`win-user`](win-user/README.md) | What the Windows functions that a Rattle program can reach may do to the calling process |
| [`win-load`](win-load/README.md) | What memory and registers the first thread of an `.exe` may start with |
| [`win-call`](win-call/README.md) | What holds when machine code calls one of them, and when the call returns. It joins `win-user` to `x86-model` |

The work is tracked in [issue 30](https://github.com/rattle-foundation/rattle/issues/30).
