# Hosted child monitor with a conditional Rattle verdict

This is a separate x86-64 Linux glibc controller. It takes the original
`SECONDS /absolute/path [literal-argument ...]` arguments and uses
`child_process/linux.c` for the child operations. It does not change the
existing monitor, library or native build script. The controller returns
the child status, 128 plus its terminating signal, 124 on a deadline,
125 on an operation error, or 2 on a malformed time limit or missing input.

The Rattle proof covers all signed 32-bit wait results, the error mapping,
the upper bound of 255 before release and the deadline branch returning
124 or a negative error. A running observation has its own sentinel 256.
The control loops have no termination proof. The final exit code is computed
in Rattle and does not depend on the byte returned by C.

The compiler issues a conditional MIR verdict. Its nine named imports are
the individual functions in main.rt. The verdict assumes they produce
valid values without panicking or exiting, subject to the listed argument
restrictions. The proof does not show that the host reports real wait or
clock values, delivers a signal, reaps a child or preserves ownership.
It leaves the C implementation, glibc constructor, process I/O, loader,
compiler, link steps, machine instructions and kernel outside the theorem.
Read the generated monitor.axioms with the verdict. The C host records
glibc's argument vector on the starting thread and relies on the controller
remaining on that thread. Only run trusted programs with this monitor.

## Replay

Use the patched lifecycle verifier and the outputs of a fresh
`verify.py --core-proof upstream` run from the same source tree.

```sh
ulimit -s 65536
python3 -B build.py --compiler /path/to/rattle --source-root /path/to/repo \
  --core-run /path/to/upstream-run --work-dir /path/to/new-output
python3 -B tests/integration.py /path/to/new-output/monitor \
  --library /path/to/repo/rattle/library/child_process
```

For a split checkout add `--child-process /path/to/child_process` to
the build command. The output must be new. The runner checks four
deliberate policy faults and a missing release axiom, verifies the
nine printed bindings and runs four smoke tests. Its receipt records
observed hashes before and after verification, and assumes stable inputs
and a trusted compiler, build host and prior receipt. Use the monitor
only after a successful receipt. The intermediate image is not runnable
as the monitor.
