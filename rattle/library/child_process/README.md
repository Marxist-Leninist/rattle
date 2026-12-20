# Child processes for Rattle on Linux

This optional library lets a native Rattle program start a trusted executable, poll it and wait for its final status. It uses the existing C foreign interface. The compiler, the verified standard library and the interpreter stay unchanged.

```rust
#![dialect(Rust)]
use child_process::{Command, ExitStatus};

fn main() {
    let mut command = Command::new("/usr/bin/printf");
    command.arg("%s\n").arg("one argument with spaces");
    let mut child = command.spawn().unwrap();
    let status = child.wait().unwrap();
    assert!(status == ExitStatus::Exited(0));
}
```

## Build and test

Use an x86-64 Linux machine with the Rattle compiler, the matching Rattle library tree, Bash, a C11 compiler, glibc 2.34 or later and Linux headers for pidfds. Cancellation requires a kernel with pidfd_open, pidfd_send_signal and waitid(P_PIDFD). The tests also use GNU timeout, GNU-compatible linker wrapping, /proc/self/fd and the standard Linux /bin/true, /bin/false and /bin/sleep commands.

From this directory with RATTLE set to the absolute compiler path, run the following commands. Keep the output in a private build directory. For a separate library tree, set RATTLE_LIBRARY to the absolute path of rattle/library.

```sh
out=$(mktemp -d)
bash test.sh "$out"
bash build.sh "$out" /absolute/path/to/main.rt
"$out/app"
```

The script builds the direct dependencies and links a native executable through the compiler's object, imports and link steps. It uses `--unproved`. The [C proof suite](proofs/) checks argument handling, resource cleanup and process control under Linux and glibc contracts. The Rattle foreign interface still has no Rattle proof verdict. Runtime tests cover status codes, signals, literal argument handling, inherited resources, launch failures, repeat waits and cancellation. Focused regressions inject transient pidfd failures and interruptions, reject unsupported reaping policies, and compare actual descriptor counts across repeated spawn/wait/release pairs. A separate Rattle executable uses a mock host to check that ECHILD permanently disables further waits and signals and releases the handle once, including on drop.

## Behaviour and limits

* Paths must be absolute and trusted. Each arg call adds one literal UTF-8 argument, including an empty one. A relative path or embedded NUL gives EINVAL. The maximum count is 4,096 strings including the executable. The OS also limits total size.
* The child receives an empty environment and inherits the working directory, user identity and standard streams. Other descriptors are closed. SIGPIPE, SIGINT and SIGTERM start with default dispositions and an empty signal mask. No shell or PATH lookup is involved. This API provides no isolation from the host filesystem or network.
* Command::status waits synchronously. Command::spawn returns a Child. Errors carry positive Linux errno values. ExitStatus distinguishes an exit code from a terminating signal.
* Child::try_wait returns None while running. Both wait operations cache the terminal status. Child::terminate requests SIGTERM and Child::kill requests SIGKILL. Both affect only the direct child and use a pidfd. Calling either on an already collected child succeeds.
* Successful spawning retains a Child even if acquiring its pidfd fails. Waiting remains available. Cancellation retries pidfd acquisition after an earlier failure; it can still return an OS error when resources, the kernel or the sandbox prevent that facility. Interrupted pidfd calls retry automatically.
* Spawning requires the default SIGCHLD disposition without SA_NOCLDWAIT; otherwise it returns ENOTSUP before creating a child. Keep that policy unchanged while children are owned. The caller must be the sole reaper for each child: do not use concurrent external waiters. Once wait or cancellation reports ECHILD, the handle permanently loses authority, closes its pidfd once and will not attempt another wait or signal using the old PID.
* Call wait after signalling. Drop closes the pidfd and attempts a single nonblocking reap. A child dropped while still running can leave a zombie.
* There is no output capture, pipeline management or interactive terminal control. The test fixture checks inherited file descriptors and signal handling in an actual child.

## Example controller

Build and run the monitor with a time limit in seconds, an absolute executable path and any literal arguments.

```sh
bash build.sh "$out" examples/monitor.rt
"$out/app" 5 /usr/bin/printf '%s\n' 'hello from a child'
```

The monitor writes elapsed time to standard error. When the deadline expires it requests termination, waits up to 500 ms before escalation, then collects the status and returns 124. An OS failure returns 125. A failure to signal can leave a child running. This example does not impose a hard real-time bound or manage grandchildren.
