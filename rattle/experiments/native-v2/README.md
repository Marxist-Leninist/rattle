# Preliminary x86-64-v2 lowering probes
This directory supports anthropics/rattle#257. It is a native instruction fixture, not a new Rattle target or compiler patch. It neither changes the default x86-64-v3 path nor extends the existing proof assumptions.
 
```sh
cc -march=x86-64-v2 -mtune=ivybridge -O2 -Wall -Wextra -Werror -o native-v2-probe probe.c lowering.S
./native-v2-probe
```
 
Pass on a physical Intel Core i5-3330 running Debian 12: 1,065,476 cases, with eight checks per case. Includes zero, one-hot words and their complements, shift counts 0 through 129, generated words, and checking that the three BMI2-style shift stand-ins preserve six arithmetic flags. The two count stand-ins return 64 on zero; their flags are not equivalent to LZCNT/TZCNT and must not be substituted where those flags are live.
 
The next integration milestone is an explicit experimental ISA profile carried through instruction selection and runtime emission, with a scalar copy/fill/compare path; instructions outside its implemented subset must fail closed. Fused floating point needs a genuinely fused fallback, not a multiply followed by an add. Current x86-64-v3 proof artifacts do not cover a new target. No emulator or v3-to-v2 execution translation was used for the measured probe.
