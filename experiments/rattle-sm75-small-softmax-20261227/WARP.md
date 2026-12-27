# Warp coverage and shuffle checks for sm_75 softmax

Run these commands from the experiment directory with Python and `z3-solver`. The solver receipt used Z3 5.5.0. A timeout, an unknown result or a missing negative control fails the run. The native disassembler cross-check is optional. Set `V1` to the original experiment directory.

```sh
python3 -B -O verify_warp.py
python3 -B -O verify_small_shfl.py . --source out --ptx --nvdisasm nvdisasm
python3 -B -O verify_shfl.py "$V1/out" --nvdisasm nvdisasm
```

The second command reads the six regenerated cubins in `out` and the generated PTX files in `build`. To check the assembler's reference images use `--source build`. Both runs produced identical reports. Omit `--ptx` when no PTX files are available. Omit `--nvdisasm nvdisasm` to run the direct operand checks alone.

## Schedule theorem

A 256-thread block owns eight rows. For a given thread, `warp = tid >> 5`, `lane = tid & 31` and `row = 8 * block + warp`. The candidate columns are `lane` and `lane + 32`. A row outside the batch exits as a whole warp. The first 32 columns suffice for the fixed-width specialization. The generic kernel loads a logit only inside the visible prefix. Physical gradient and probability loads and output stores are bounded by the actual width. Masked output positions still need a store.

The model requires positive unsigned 32-bit batch size B, width N from 1 through 64, B × N at most 2³² elements, aligned nonoverlapping contiguous buffers with a valid base and span, and a one-dimensional grid of `1 + ((B - 1) >> 3)` blocks. The fixed kernel requires N = 32 and no causal mask. The causal proof assumes the PTX unsigned remainder contract. Its bound covers any residue below the positive divisor. A zero period selects the entire row.

The solver found no counterexample in 21 obligations. They cover the grid and row arithmetic, both directions of element ownership, unsigned indexing, split byte offsets, causal limits, the fixed-width specialization and butterfly coverage. Each lane starts with a symbolic 64-bit set of visible column indices. At each XOR stage the two input sets must be disjoint. After distances 16, 8, 4, 2 and 1 every lane has exactly the visible set, including the empty case. Another check covers the original kernel's second reduction of eight warp summaries. Ten deliberately incorrect variants each produced a counterexample.

## Binding to the images

The six small kernels contain 12 reduction chains. All 60 immediate SHFL.BFLY selectors, clamps, source registers and destinations agreed with the disassembler. Direct checks also linked the 60 FMNMX or FADD merges to the preceding shuffles and checked that intervening loads or address calculations leave live registers alone. The entry sequence checks the row computation, batch comparison, early exit and lane mask. The projected PTX checks include the launch shape, integer predicates, all 27 static global accesses, full member masks and shuffle distances. The negative controls rejected 1,284 operand mutations after image identity checks and 34 PTX changes. The assembler and regenerated images count once.

For the two original controls, 24 immediate shuffles and two register-form helper shuffles agreed with the disassembler. The checker covers 64 static slots including the helper WARPSYNC instructions, nine relative calls and their static argument setup. It rejected 6,144 single-bit changes, one for each of the low 96 bits of those slots. These tests run after image identity checks.

## Limits

The formal model tracks input sets, guards and indices. It assumes synchronized execution of the named lanes and the defined XOR mapping. It does not model FP32 arithmetic, the PTX compiler, memory lifetimes, the proprietary decoder, issue timing, driver execution or the full control-flow graph. The PTX checker matches a restricted source projection. The instruction checker uses selected encoding patterns, with scheduling bits outside its scope. The NVIDIA disassembler reported old ELF mode and disabled dataflow analysis on the six small images. Its output was used only for operand comparison. The register-link checks run separately on raw instruction fields.
