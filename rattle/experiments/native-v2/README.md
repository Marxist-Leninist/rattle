# Preliminary x86-64-v2 lowering probes
This directory supports anthropics/rattle#257. It is a native instruction fixture, not a new Rattle target or compiler patch. It neither changes the default x86-64-v3 path nor extends the existing proof assumptions.
 
```sh
cc -march=x86-64-v2 -mtune=ivybridge -O2 -Wall -Wextra -Werror -o native-v2-probe probe.c lowering.S
./native-v2-probe
```
 
The original fixture passed 1,065,476 vectors on a physical Intel Core i5-3330 running Debian 12. The expanded flag fixture retains the same input vectors: 16,900 edge vectors (zero, all ones, one-hot words and their complements, each with counts 0 through 129) plus 1,048,576 generated vectors. It performs 5,327,380 reference value checks and 6,390,528 flag-preservation trials. The three BMI2-style shift stand-ins are each checked with all 64 initial combinations of CF, PF, AF, ZF, SF and OF per edge vector, and one deterministic combination per generated vector. A flag trial verifies that the requested flags were actually seeded and that the candidate preserved them. Failures print the operation, operands and, when relevant, the expected, initial and final flags.

The expanded fixture passed on x86-64 Linux, including a physical Intel Core i5-3330 with Linux 6.1 and no AVX2. Two deliberate flag bugs (not seeding CF and clearing CF after a shift) caused the test to fail on a separate x86-64 Linux host; a caller-clobbered R11 control still passed. The two count stand-ins return 64 on zero; their flags are not equivalent to LZCNT/TZCNT and must not be substituted where those flags are live. Passing this fixture is empirical evidence about these stand-ins against a C reference, not a proof of the CPU, kernel or compiler.
 
The next integration milestone is an explicit experimental ISA profile carried through instruction selection and runtime emission, with a scalar copy/fill/compare path; instructions outside its implemented subset must fail closed. Fused floating point needs a genuinely fused fallback, not a multiply followed by an add. Current x86-64-v3 proof artifacts do not cover a new target. No emulator or v3-to-v2 execution translation was used for the measured probe.
