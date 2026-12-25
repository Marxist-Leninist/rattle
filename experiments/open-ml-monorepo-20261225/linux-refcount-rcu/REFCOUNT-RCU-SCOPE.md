# Completed refcount transitions and RCU snapshot model

Source pin: Linux stable v6.18.64, Git commit `fd7cfd39c88596fec816639ad83cbf3e9d316372` from `gregkh/linux`.

| Source | SHA256 | Scope |
|---|---|---|
| `include/linux/refcount.h` | `138348cedf2dd2ee4bb5defb880c575db997dab0561abdd805534d83750dca80` | completed operations 174–190, 216–238, 281–292, 387–403 |
| `lib/refcount.c` | `d35f23e0b0e7b5c1348009c7bb0dddfdd5826cb26d0fdb35ddef2ba19e34b1e8` | saturation 13–36, dec-if-one 55–60 |
| `kernel/rcu/tree.c` | `e44083c2f67df3a0de8f08a7a59d42c7d854d283c66b7e481b64a9fc36f2ef73` | synchronize_rcu semantics |
| `include/linux/rcupdate.h` | `3162164dd021f8f3880de7c188cb5cde34908b1fcfeaebe9554b91b2622849a5` | RCU interfaces and ordering |
| `Documentation/RCU/whatisRCU.rst` | `e9ce7389a5be3dc2cc31ac27a28c3592c3b5e5f27853382d6033b559f896947f` | grace-period semantics |

Rattle checked all eight arithmetic and two-reader snapshot contracts, typing/MIR, native executable verdict and native smoke. All eight deliberately false Rattle variants failed at their intended function goals with RC1. The Python oracle compares a signed wrapped arithmetic/branch interpretation to an independently expressed unsigned completed-operation model: 100,084 refcount inputs, of which 49,930 are inside the nonnegative limited-acquire domain; every candidate comparison passed. Six intentionally incorrect operation variants each disagreed (50,160, 6, 50,154, 6, 6, 5). The finite abstract RCU model explored 34 states, 66 transitions without allowing a reclaimed old object to remain accessible to an old reader. Both incorrect-grace controls produce a three-action counterexample.

Constraints: one operation completed with no concurrent mutation, stable externally protected object, unit refcount increment/decrement, 32-bit signed representation, exact model of completed saturation rather than intermediate atomic states. The source explicitly requires callers to protect object lifetime and distinguishes relaxed/acquire/release orders. Return true from an already-invalid saturated count is **not** a proof of valid ownership. The RCU model assumes a correctly published mapping and grace snapshot; at most two readers and one critical section each, no nesting, no repeated epochs. No actual Linux RCU algorithm, memory-order proof, Linux API execution, generic C compiler refinement, or kernel binary proof is established. Actual official LKMM execution remains open separately.
