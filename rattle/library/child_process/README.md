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

The script builds a native application with `--unproved`. The build checks
the C declarations against [abi.h](abi.h). The tests cover literal arguments,
mutable descriptor outputs, descriptor zero, terminal status caching, repeated
launches, malformed host returns, interrupted calls and lost ownership.

### Check the final monitor before use

Run the following in a private directory with the Rattle and library paths
set as above. This build also needs Python 3.10+, Z3 and a kernel with pidfd
support. The output path must be new.

```sh
bash build_checked.sh "$out/release"
"$out/release/monitor" 5 /usr/bin/printf '%s\n' 'hello from a child'
```

The checked build runs the live tests and kernel protocol checks. It then
validates the four compiled foreign adapters and six compiled lifecycle
helpers in the candidate monitor. It publishes the file named `monitor`
only on success. A changed helper source invalidates its recorded Rattle
proof. [Verification instructions](verification/) explain the separate
proof runs and the assumptions each one makes. There is no whole-program
Rattle verdict for this native build.

### Reproduce the proofs

The [Rattle proofs](verification/rattle_lifecycle/) check six production
helpers against total contracts. They cover observation and ownership,
descriptor handover and decoding the host results. The [binary checks](verification/abi/)
test those contracts and the four foreign calls on the linked x86-64 monitor.

The [C checks](verification/) cover argument construction, spawn and process
control under explicit contracts. The [integrated spawn audit](verification/c_spawn/)
checks source tokens and dependency hashes. The [direct-source lifecycle checks](verification/c_lifecycle/)
recover the original function bodies after stripping proof annotations.
The [Linux source checks](verification/kernel/source/) cover selected pidfd paths
under modelled kernel dependencies. These checks assume valid caller storage,
exclusive child ownership and a stable signal policy. They give no general
guarantee for the compiler, the whole kernel or eventual signal delivery.

## Behaviour and limits

* Paths must be absolute and trusted. Each arg call adds one literal UTF-8 argument, including an empty one. A relative path or embedded NUL gives EINVAL. The maximum count is 4,096 strings including the executable. The OS also limits total size.
* The child receives an empty environment and inherits the working directory, user identity and standard streams. Other descriptors are closed. SIGPIPE, SIGINT and SIGTERM start with default dispositions and an empty signal mask. No shell or PATH lookup is involved. This API provides no isolation from the host filesystem or network.
* Command::status waits synchronously. Command::spawn returns a Child. Errors carry positive Linux errno values. ExitStatus distinguishes an exit code from a terminating signal.
* Child::try_wait returns None while running. Both wait operations cache the terminal status. Child::terminate requests SIGTERM and Child::kill requests SIGKILL. Both affect only the direct child and use a pidfd. Calling either on an already collected child succeeds.
* Successful spawning retains a Child even if acquiring its pidfd fails. Waiting remains available. Cancellation retries pidfd acquisition after an earlier failure; it can still return an OS error when resources, the kernel or the sandbox prevent that facility. Interrupted pidfd calls retry automatically.
* Spawning requires the default SIGCHLD disposition without SA_NOCLDWAIT; otherwise it returns ENOTSUP before creating a child. Keep that policy unchanged while children are owned. The caller must be the sole reaper for each child: do not use concurrent external waiters. Once wait or cancellation reports ECHILD, the handle permanently loses authority, closes its pidfd once and will not attempt another wait or signal using the old PID.
* A malformed spawn result, wait status or stop error produces EIO. An invalid
  wait status also retires the handle because the host may have reaped the
  child. Do not close or replace the child descriptor through another thread,
  signal handler or shared descriptor table.
* Call wait after signalling. Drop closes the pidfd and attempts a single nonblocking reap. A child dropped while still running can leave a zombie.
* There is no output capture, pipeline management or interactive terminal control. The test fixture checks inherited file descriptors and signal handling in an actual child.

## Example controller

Build and run the monitor with a time limit in seconds, an absolute executable path and any literal arguments.

```sh
bash build.sh "$out" examples/monitor.rt
"$out/app" 5 /usr/bin/printf '%s\n' 'hello from a child'
```

The monitor writes elapsed time to standard error. When the deadline expires it requests termination, waits up to 500 ms before escalation, then collects the status and returns 124. An OS failure returns 125. A failure to signal can leave a child running. This example does not impose a hard real-time bound or manage grandchildren.

## Proof evidence integrity

The verification runners also check that their evidence belongs to the reviewed
inputs. The C lifecycle runner pins the full reviewed linux.c source file,
including declarations and preprocessing directives outside extracted bodies.
The Rattle helper runner binds reused caches to a successful receipt and checks
source, tool, dependency and generated-input bytes at the recorded boundaries.

The [20 December 2026 replay receipt](verification/proof-admission-receipt.json)
records a fresh logic/core-contract check, the final helper replay, the 184-goal
C lifecycle replay, deliberate-fault checks, 21 runner regressions and three
real command-line input rejections. The regression index is a score for those
21 defined tests; it is not whole-system proof coverage. The native build's
existing `--unproved` status and the documented foreign/kernel assumptions
remain unchanged.
