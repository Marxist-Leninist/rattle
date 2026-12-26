# Rattle gate for repeated coordination text

This pure function returns 1 exactly when the four unsigned 32-bit arguments
are (1, 1, 1, 0). Any other combination returns 0 and the caller keeps the
full text. There are no pointers or global state in the Rattle function.

| Argument | Meaning |
| --- | --- |
| named | The caller has a stable, unambiguous identity within this session and audience. |
| same | The bytes and revision of this static block match the block previously delivered in full to that caller. |
| fresh | The last full delivery lies inside the refresh window. A missing timestamp, clock reversal or expiry clears this flag. |
| forced | The caller or server requires a full response. |

Compute the flags from trusted state. A repeated short reply must not move
the last full delivery forward. Keep live updates, warnings and required
instructions outside this optimisation. Avoid sharing acknowledgement
state across principals, sessions, tools or text revisions. On uncertainty,
load failure or an invalid flag, return the original full response.

## Build and verify

Use a Linux x86-64-v3 toolchain with the fork's shared-image verdict support,
a matching checked core, Python 3 and a C linker. The recorded run used
a checkout at `8320c3e803ed242f4a8eadffd26fbbf10d64704d`. The receipt
identifies the actual compiler and core files by SHA-256. Configure these
absolute paths before running the build.

| Environment variable | Input |
| --- | --- |
| RATTLE | Compiler executable with shared-image verdict support |
| RATTLE_CORE | Checked core directory with core.rti, core.rtc, core.rto, core.contracts and core.theorem |
| RATTLE_LOGIC | Directory containing vchk_fresh and verdict.hashes |
| RATTLE_PROFILE | JSON file with a logic array of pairs of module names and absolute source directories |
| RATTLE_HOST | Rattle Linux host logic source directory, normally rattle/logic/linux/host/src |

Run `python3 build.py`. The script creates a fresh checked-* directory,
runs the theorem and typing checks, validates both executable and shared
images at `-O3` with fallback disabled, and executes the native
tests. A receipt is written only after seven deliberately incorrect
implementations fail their theorem checks. Run `python3 probe.py checked-XXXX`
with the printed directory to repeat the ABI tests and exercise eight
concurrent threads. Run the probe on a trusted build before loading the
library in a service. The recorded Linux build requires glibc 2.34 or later.

## Python boundary

Bind the symbol only from a trusted, pinned build. Check the file digest
against the approved release before loading. Explicitly validate Python
flags before conversion because ctypes can wrap large integers to uint32.

```python
import ctypes as C

gate = C.CDLL(approved_path).sg_can_compact
gate.argtypes = [C.c_uint32] * 4
gate.restype = C.c_uint32

def shorten(named, same, fresh, forced):
    flags = (named, same, fresh, forced)
    if any(type(flag) is not bool for flag in flags):
        return False
    return gate(*flags) == 1
```

## What was checked

The theorem establishes the binary result and both directions of the gate
condition for Rattle's intermediate representation. The shared verdict lists
the checked C export in sg_gate.so.axioms. Correct flag derivation, delivery,
the foreign caller, compiler backend, linker, executable and host remain
outside the proof. The probe checks the linked implementation on 6,561
boundary combinations and 65,536 calls split across eight threads.

The verdict requests 4 MiB of table space and a 2 MiB stack. These size
limits apply to this scalar gate. Re-evaluate them when changing the
program. Exceeding the runtime limits can terminate the host process.
