# Linux child processes from Rattle (experimental)

A standalone extension for starting an ordinary, caller-selected executable
and collecting its status from Rattle. It runs the absolute path directly;
it does not search PATH, involve a shell, or interpret arguments as commands.

```rust
mod process;
use process::{run_wait, ChildStatus};

fn main() {
    let status = run_wait("/usr/bin/true", &[]).expect("run trusted executable");
    assert_eq!(status, ChildStatus::Exited(0));
}
```

The Rattle module validates input and owns the NUL-terminated buffers while
the small C bridge calls `posix_spawn` and reaps the child with `waitpid`
(retrying interruptions). It accepts up to 31 UTF-8 arguments plus the
executable, each at most 4,095 bytes, with no embedded NULs. An empty argument
is preserved. The child receives an empty environment; stdin, stdout and
stderr are inherited and descriptors numbered 3 and higher are closed.
The child inherits the current directory and normal OS identity; **this
does not sandbox it**. Call only programs and paths you trust. Host errors
carry Linux errno numbers; a normal exit code, including 127, and termination
by a signal are represented separately. If the application ignores SIGCHLD, sets
SA_NOCLDWAIT or independently reaps this child, the wait can fail with ECHILD.

This is a synchronous Linux x86-64 prototype. It does not provide signals,
timeouts, asynchronous handles, output capture, or custom child environments.
Use the included fixture and normal inherited stdio to test it. It needs a
C compiler and glibc 2.34+ for `posix_spawn_file_actions_addclosefrom_np`.
Rattle and glibc are linked via the toolchain's foreign-image route. The
[C proof](proofs/) checks the example bridge under explicit Linux and glibc
contracts. The foreign interface remains unproved by Rattle. The program
run by the child is outside the proof.

## Repeat the real executable test

Use Rattle source and compiler pinned to
`3237c1496bb7566637d2bacf51c67d8c984d4e56`.

```sh
RATTLE_BIN=/path/to/rattle RATTLE_SRC=/path/to/repo/rattle bash test.sh
```

The test builds a native Rattle executable and a benign C fixture, then checks
literal punctuation, spaces, empty and UTF-8 arguments, environment stripping,
descriptor closure, exit codes, signal status, permission errors, unknown
paths, and rejected inputs.
