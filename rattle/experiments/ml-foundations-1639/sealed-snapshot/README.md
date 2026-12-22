# Opt-in immutable read-only snapshots

Open a trusted regular Linux input, copy at most 16 MiB to an anonymous
`memfd`, apply and verify WRITE, GROW, SHRINK and SEAL seals, and only then
map it read-only. Empty inputs skip mapping. The safe Rattle surface owns
an opaque handle and copies bounded slices; it never exports the descriptor
or pointer. This leaves upstream and compiler defaults untouched.

Run on x86-64 Linux with a compatible Rattle compiler, matching libraries,
a C compiler and libc/kernel support for `memfd_create` and file seals:

```sh
export RATTLE=/absolute/path/to/compiler
export RATTLE_LIBRARY=/absolute/path/to/rattle/library
bash test.sh /path/to/new-test-directory
```

This is an **unproved** FFI pilot. The snapshot bytes cannot be changed
through regular file writes after the Linux seals are installed, assuming
a conforming kernel. It is not zero-copy ingest, a crash-durable file,
or an atomic capture of a file with concurrent writers: the before/after
metadata check rejects detected modifications, not every possible race.
Use trusted stable regular files; only the final path component is denied
if it is a symlink. The cap is per snapshot, not an application-wide quota,
and protects a pilot, not arbitrary model-weight files.

The next verified step is to model sealed-file operations in Rattle and
connect that model to a reviewed Linux execution boundary. The C shims,
kernel, and native artifact have no proof verdict.

## Exact windows in larger files

The optional C entry point `rt_snapshot_open_region` selects an exact byte offset
and count. The 16 MiB limit applies to the selected region. A request beyond the
end of a regular file fails with ERANGE. A zero-length request can start at EOF.
The existing whole-file function retains its original cap. The
[Python integration](../bridge/README.md) exercises this separate entry point.
