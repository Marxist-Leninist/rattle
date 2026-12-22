# ML building blocks (upstream issue 1639)

These experiments address concrete engineering gaps raised in [the upstream discussion](https://github.com/anthropics/rattle/issues/1639). None changes the default compiler or its proof claims, and they don't establish the reasons for upstream design decisions.

- **bf16**: portable conversion with a checked rounding rule; no bf16 compiler type or native arithmetic.
- **sealed-snapshot**: bounded (16 MiB), copy-first Linux read-only mapping of a sealed immutable snapshot. The arithmetic range lemma in `model/` was separately checked, not linked as a proof of the native FFI or the kernel. No claim of zero-copy, complete large-weight support, or atomic capture of an actively changing source.
- **ffi**: a proved arithmetic core with a functionally tested, explicitly unproved scalar C/Python shared-library boundary.
- [**BF16 snapshot reader**](bridge/README.md) combines the rounding and range checks with a Python-callable reader for bounded regions of large files. The packed-input optimiser regression has its own replay test.
