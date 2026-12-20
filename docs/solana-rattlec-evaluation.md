# Evaluating the external Solana Rattle compiler

[RattleSolana/rattlec](https://github.com/RattleSolana/rattlec) is a separate compiler for Solana sBPF v3, not the Anthropic x86-64 Linux backend in this fork. Pinned source: 109dccc01e11351735b1d96b33fba8f4c6960118. WASM Git blob: 21dcf63c0f5ad1957f7a3af2278e2dc38fc099b4.

## Reproduced offline

The pinned WebAssembly compiler was checked for zero imports and run under an unprivileged account. It produced deterministic sBPF ELF files for the published hello and counter examples, at 736 and 2,256 bytes respectively. An invalid statement reported the correct source line. Changing a postcondition to a contradictory one left the bytes unchanged: this compiler does not check contracts. No output was executed in Solana's VM or deployed.

The upstream AMM swap numbers (545 compute units versus 743 for Pinocchio) are Solana VM measurements, not Linux CPU latency or decoder throughput. We did not reproduce them. The native i5-3330 exposes AVX but not AVX2; the earlier host illegal-instruction problem is a different backend issue. The physical machine was busy with the 13B final merge and was not used for a compiler benchmark.

## What this fork takes from it

Keep the test order: confirm identical outputs on the same cases before comparing speed. Record the host ISA and emitted target. Check that failures point to the correct source line and distinguish compiled output from proved output. This is a separate offline regression harness, not a new dependency or a transplanted compiler backend.

To reproduce, save the pinned upstream files playground/rattlec.wasm, examples/hello.rt and examples/counter.rt into an otherwise empty working directory. Verify the WASM Git blob shown above. Run the harness from that directory under a non-privileged account with a short timeout. The harness refuses modules with host imports and does not execute the emitted ELF.
