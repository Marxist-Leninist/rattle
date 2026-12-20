# Checking the Linux child argument vector

Run these commands from this directory. The recorded run used Python 3.12,
Frama-C 25.0-beta (Manganese) with WP, Why3 1.5.1, CVC4 1.8 and Z3 4.8.12.
The Debian 12 packages for Frama-C and Why3 include the WP plugin.

```sh
why3 config detect
frama-c -wp-detect
python3 check.py
python3 check.py --initialization
```

The runner reads `../../linux.c` directly. Use `python3 check.py --emit-only`
to inspect the verification translation unit. A positional argument can select
another copy of `linux.c`. The runner prints the SHA-256 of the entire file and
pins the exact bytes from the `rt_child_spawn` signature up to the declaration
of `envp`. It inserts ACSL annotations, supplies types and external contracts,
and ends the prefix with a synthetic successful return. It leaves the production
file untouched. Review changes to the prefix before updating its pinned digest.

The recorded main run discharged 155 of 155 goals.
The initialization check discharged 183 of 183 goals.

## What the proof establishes

WP checks both loops by induction over all admissible lengths, with no
unrolling bound. The first loop counts NUL bytes in each scanned prefix.
After the final NUL it has counted between 1 and 4096 strings on paths that
proceed to allocation. There is room for the extra pointer. The allocation
count, element size and product are checked before calling the allocator.

The second loop writes a pointer only when its index is strictly below the
string count. Slot zero points at the input. For every NUL except the last,
the slot numbered by the count through that NUL points at the following
byte. This includes empty arguments. The other argument slots hold non-null
readable pointers and the trailing slot remains null. WP also checks both
loop variants, memory accesses, signed arithmetic and unsigned overflow.
All prefix returns leave the caller's descriptor output at -1.

The runner checks the WP JSON totals and each distinct goal's verdict.
A missing goal family, timeout, unknown result or unproved obligation fails
the run. WP issues a warning about the missing function-level
`assigns` clause. This harness has no callers. The proof makes no general
claim about which memory an external caller can expect the function to preserve.

## Checking initialized reads

The second command adds Frama-C's optional initialization checks. In the
first model WP did not track initialization of the two external return
values or preserve input initialization across writes through the allocated
pointer. For this check, two additional parameters represent the initialized
results of the policy query and allocation. The allocation can fail. On
success its storage is separate from the input and output, has the required
capacity and is initialized with a null final slot. The same loops run with
an added invariant that the input remains initialized. This second model
does not evaluate the allocation arguments. The first proof checks those
expressions and all three allocator preconditions. The two runs overlap and
their goal counts should be reported separately.

## Assumptions and scope

- The target is Linux x86-64. The output pointer is writable. When the length
  is at least two, the input slice is readable, initialized and separate from
  the output. Length is at most `PTRDIFF_MAX`.
- The harness represents plain `char` pointers as unsigned-byte pointers.
  The prefix only stores those pointers. It never reads a byte through the
  converted type. All byte tests use the original `uint8_t` input.
- The policy query returns a nonnegative integer and leaves the modeled
  memory unchanged. The allocator returns null or a writable array of the
  requested size with null pointer values in every slot. This uses the
  all-zero null representation on the target. These external contracts are
  assumptions.
- The proof ends immediately before `envp`. It makes no claim about process
  creation, resource cleanup, the allocator implementation, concurrency,
  system-call behavior or compiled machine code.
