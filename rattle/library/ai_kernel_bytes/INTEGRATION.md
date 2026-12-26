# Integration into an AI instruction emitter

The qualified SwiGLU source has a concrete insertion point: `put_insn(out: &mut [u8; 2984], pos, lo, hi)`. Its precondition is `pos + 16 <= 2984`, and its postcondition covers only the returned position. The new `write_instruction::<2984>` accepts the same bounds and additionally establishes complete array content. The helper replacement is one library call with a stronger postcondition.

No existing qualified SwiGLU or LastKV source, native library, cubin, result or receipt was changed by this component. Its receipts qualify the reusable writer. A separate LastKV candidate is being integrated by the GPU qualification workstream; that candidate needs its own receipts.

## Remaining composition obligations

For an instruction-word list `W` of length `m`, emitted at byte offset `s`, an enclosing emitter must prove:

1. Its final array is the initial array updated in order with `store_instruction` at offsets `s + 16*i`, for every `i < m`.
2. Its returned position is `s + 16*m`, with sufficient capacity and nonoverflowing arithmetic.
3. Decoding at `s + 16*i` and `s + 16*i + 8` recovers `W[i]`'s low/high words. The new per-instruction decoding and frame lemmas supply the local facts; a composition/induction lemma must show that later writes preserve earlier slots.
4. Every byte outside the complete instruction span is preserved.
5. The emitter's word list equals the list whose modeled ISA behavior is proved. Byte correctness alone establishes no ISA semantics.

For the qualified SwiGLU body's 12 instructions, `s = 1760` and the final position is `1952`. Its current `put_verified_swiglu` requires the modeled SwiGLU specification for the supplied words but promises only the final position. It needs the complete array-update postcondition above to connect those words formally to the emitted body bytes.

A full cubin claim also needs content/frame contracts for header, constant-data, padding, NOP, epilogue and suffix writers. Their offsets and section metadata must show that they preserve the instruction span and put it in the intended ELF section. Existing executable cubin checks remain independent evidence until those composition obligations are proved.

## Separate qualification

Use new source and artifact names. Add this library's `.rti`, `.rtc`, `.contracts` and `.rte` inputs with the same compiler/core dependency versions; do not mix serialized interfaces from another toolchain generation. Recheck theorem and typing, obtain a fresh native verdict, and compare every emitted cubin byte against its retained qualified counterpart. Keep those receipts separate from prior kernel and training results.
