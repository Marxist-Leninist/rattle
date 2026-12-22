# Bootstrapping

The Rattle compiler is written in Rattle, so something else has to compile it first. We use AnTT for this, which means that you can build the whole toolchain from source without a prebuilt Rattle binary. See [building from source](../README.md#building-from-source) for the commands.

## Stages

`bootstrap.sh` runs a fixed schedule, similar to rustc's.

| Stage | Built by | Result |
|---|---|---|
| 0 | Cargo | AnTT |
| 1 | AnTT | A slow compiler without the prover |
| 2 | Stage 1 | The full compiler |
| 3 | Stage 2 | A dev build, which is fast enough to run O3 |
| 4 | Stage 3 | An O3 build |
| 5 | Stage 4 | Another O3 build, which must match stage 4 byte for byte |

For stage 1, AnTT runs a small Rattle compiler that is itself written in AnTT. [The reference front end](../reference/README.md) lowers source to MIR, and a simple backend in `backend/` turns that MIR into an executable. This backend is verified against [the same theorem](../compiler/backend/refinement/README.md) as the main compiler, and AnTT checks its proof directly. That theorem assumes that the reference's MIR never faults, which we don't prove.

## Memory

`bootstrap.sh` runs a job on each core, but only as many as the free memory holds. It counts 4 GiB for each copy of AnTT in stage 1, and 1 GiB for each compiler in the later stages. `JOBS` sets the number instead, for Cargo too, so `JOBS=1` runs one job at a time. Set it on a machine that you share, and in a container, whose own limits the script doesn't see. A few steps of stage 1 need more, whatever `JOBS` is: see [the reference's README](../reference/stage0/README.md).

## After a failure

Each run starts again from stage 0 and empties the stages' folders, but `build/rattle` stays as it was until there is a new one. If a later stage fails, the next run can start from a compiler that the failed one built, as in `./bootstrap.sh build/stage1/bootstrap`. That saves the hours in AnTT, and it still trusts no binary from elsewhere. The script moves such a compiler to `build/given` first.

If stage 1 itself stopped, and no source has changed since, AnTT can go on from there:

```sh
ANTT_CACHE_DIR=$PWD/build/stage1/antt-cache bash -euc 'source bootstrap/steps.sh; compile_with_antt build/stage1/bootstrap'
./bootstrap.sh build/stage1/bootstrap
```

## Rechecking proofs

The `rattle` executable normally checks proofs itself, so a buggy compiler could accept a bad proof. For a program without `async`, assembly, or foreign code, you can instead [recheck its proofs](recheck/README.md) with AnTT alone and then compile it with the bootstrap backend.

## What is trusted

- AnTT and the Rust toolchain that builds it.
- The reference front end, which is not verified.
- The semantics of MIR and the model of x86 and Linux.
- The shell scripts that drive the build.

The final `rattle` executable is not verified, since it statically links AnTT (written in Rust) and `bootstrap.sh` builds it without checking proofs. [BACKEND.md](BACKEND.md) has the precise theorem, the full trusted base and the backend's design.
