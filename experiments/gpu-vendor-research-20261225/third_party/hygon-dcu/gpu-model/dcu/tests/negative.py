# Negative tests for the DCU model. Each one changes the model in a copy of `Dcu`, in one place: the code of a kernel,
# the requests a kernel makes, what an instruction does, the fuel, what a memory answers, how a launch runs, what an
# atomic makes of a word, what a wave enters with, or the measures the claims are written with. The checker must then
# refuse the claim or the theorem that speaks of it, and must admit everything again once the copy is as the tree. A
# mutation that the checker accepts would be a theorem that says less than it seems to, or a model that does not say what
# it seems to.
#
# A mutation counts as refused only where a claim or a theorem that stands on it is refused, in a file other than the
# one changed: so the changed declaration is one the checker admits, and it is what it means that something notices.
# Where the file changed holds claims of its own that would notice too (`Checked` holds the claims written with its
# measures), the mutation is here only if the claims of that file all stand: the others would be counted for a refusal
# that the file itself gives. So `snap` reading the share is not here: every claim of `Checked` written with `snap`
# refuses it, and `Examples.Measures` does too.
#
# These mutations were chosen by the author of the claims, and are a sample: `auditprobe.py`, beside this file, holds
# sixteen changes chosen by an audit instead, of which fifteen were noticed by nothing in the first version.
#
# A run of the checker that gives no verdict, as one that dies of a fault of its own does, is made again, at most four
# times; it is never taken for a refusal. A mutation whose run gives none says `NO VERDICT`, and the script ends with
# `SOMETHING WRONG`.
#
# Usage: python -I negative.py            (the checker is `antt` on PATH, or what the variable ANTT names)
import io, json, os, shutil, subprocess, sys, tempfile

tests_dir = os.path.dirname(os.path.abspath(__file__))
antt_dir = os.path.normpath(os.path.join(tests_dir, "..", "antt"))


def path(p):
    return os.path.abspath(p).replace("\\", "/")


KERNELS, CODE, INTERP, STATE = "Examples/Kernels.antt", "Examples/Code.antt", "Exec/Interp.antt", "State/State.antt"
TRIES = 4  # how many times a run of the checker that gives no verdict is made, at most
INTER, SCOPED, RUNNING, WAVES, MEM = ("Memory/Interleave.antt", "Memory/Scoped.antt", "Memory/Running.antt",
                                      "Memory/Waves.antt", "Memory/Mem.antt")
EVENT, CHECKED = "Base/Event.antt", "Examples/Checked.antt"
INSN, ARITH = "Insn/Insn.antt", "Insn/Arith.antt"

STORE_I = "i-ask L a (store l sp x v) s = some (tt, record s { mem = put (L.group a) sp x v s.mem })"
LOAD_I = "i-ask L a (load l sp x) s = some (get (words (L.group a) sp s.mem) x, s)"
ATOM_I = "    some (old, record s { mem = put (L.group a) sp x (applied op old) s.mem })"
WRITE_S = "keep a l (record { group = L.group a; lane = l; space = sp; at = x; val = v }) s)"
STORE_S = "  s-ask L a (store l sp x v) s =\n    [ (tt, %s ]" % WRITE_S
PUT_S = "put g lds x v m = record m { lds = set m.lds g (set (get m.lds g) x v) }"
# The line of `Exec.Interp` that makes `s_alu` of its operands: the result in `d`, and in `scc` whether it is not 0.
ALU_LINE = ("pure (flagged (nonzero (alu (op-of op) (src s a) (src s b))) "
            "(onward (put d (alu (op-of op) (src s a) (src s b)) s)))")

mutations = [
    # The code of a kernel. The theorem about the kernel stands on the code being the code of its program, which is
    # `refl`: so each of these is refused there first.
    (CODE, "sb: sub becomes add, and the other wave's place is 4 + 4 * w",
     [("  v-alu sub 3 (vreg 3) (vreg 0),\n", "  v-alu add 3 (vreg 3) (vreg 0),\n")],
     ["sb-code-to-code", "run-sb-code", "sb-code-leaves"]),
    (CODE, "sb: the second store stores 1, not the word read",
     [("  v-alu add 4 (vreg 0) (same (k 8)),\n  v-store-dword vm 4 0 (vreg 3),\n",
       "  v-alu add 4 (vreg 0) (same (k 8)),\n  v-store-dword vm 4 0 (vreg 2),\n")],
     ["sb-code-to-code", "run-sb-code", "sb-code-leaves"]),
    (CODE, "sb: the fence is gone",
     [("  v-alu add 4 (vreg 0) (same (k 8)),\n  v-store-dword vm 4 0 (vreg 3),\n  s-fence system,\n  s-endpgm ]",
       "  v-alu add 4 (vreg 0) (same (k 8)),\n  v-store-dword vm 4 0 (vreg 3),\n  s-endpgm ]")],
     ["sb-code-to-code", "run-sb-code", "sb-code-leaves"]),
    (CODE, "sb: the first store stores 0",
     [("  v-mov-b32 2 (same one),\n  v-store-dword vm 0 0 (vreg 2),\n",
       "  v-mov-b32 2 (same zero),\n  v-store-dword vm 0 0 (vreg 2),\n")],
     ["sb-code-to-code", "run-sb-code", "sb-code-leaves"]),
    (CODE, "sb: the shift takes 3 bits, not 4",
     [("  v-alu lshr 0 (vreg 0) (same (k 4)),\n  v-mov-b32 1 (same zero),\n",
       "  v-alu lshr 0 (vreg 0) (same (k 3)),\n  v-mov-b32 1 (same zero),\n")],
     ["sb-code-to-code", "run-sb-code", "sb-code-leaves"]),
    (CODE, "vadd: the second load loads from a again",
     [("  v-alu add 4 (vreg 1) (same (k (4 * (b - a)))),\n", "  v-alu add 4 (vreg 1) (same (k 0)),\n")],
     ["vadd-code-to-code", "run-vadd-code", "vadd-code-leaves"]),
    (CODE, "vadd: the store stores the first word, not the sum",
     [("  v-alu add 6 (vreg 1) (same (k (4 * (c - a)))),\n  v-store-dword vm 6 0 (vreg 5),\n",
       "  v-alu add 6 (vreg 1) (same (k (4 * (c - a)))),\n  v-store-dword vm 6 0 (vreg 3),\n")],
     ["vadd-code-to-code", "run-vadd-code", "vadd-code-leaves"]),
    (CODE, "vadd: the shift makes 8 bytes to a word",
     [("  v-alu lshl 1 (vreg 1) (same (k 2)),\n", "  v-alu lshl 1 (vreg 1) (same (k 3)),\n")],
     ["vadd-code-to-code", "run-vadd-code", "vadd-code-leaves"]),
    (CODE, "least-code: the compare says equal, so that the wave 1 reports too",
     [("  s-cmp lt (sreg 7) one,\n", "  s-cmp eq (sreg 7) one,\n")],
     ["least-code-wave-1", "least-code-interleave", "least-code-scoped"]),
    (CODE, "twice-code: the other wave's place is 4 + 4 * w",
     [("  v-alu sub 2 (vreg 2) (vreg 0),\n", "  v-alu add 2 (vreg 2) (vreg 0),\n")],
     ["twice-code-wave-1", "twice-code-interleave", "twice-code-scoped"]),
    (CODE, "twice-code: there is no second barrier",
     [("  v-store-dword lds 0 0 (vreg 4),\n  s-barrier,\n  s-cmp eq (sreg 8) zero,\n  s-cbranch scc1 17,",
       "  v-store-dword lds 0 0 (vreg 4),\n  s-cmp eq (sreg 8) zero,\n  s-cbranch scc1 16,")],
     ["twice-code-wave-0", "twice-code-wave-1", "twice-code-interleave"]),
    (CODE, "offset-code: the atomic has no offset, and goes to the word at 0",
     [("  v-atomic 3 lds 0 4 atom-add (vreg 2),\n", "  v-atomic 3 lds 0 0 atom-add (vreg 2),\n")],
     ["offset-code-wave-0", "offset-code-interleave", "offset-code-scoped"]),
    (CODE, "own-code: each lane reads the word at 1, where it has not written",
     [("  v-store-dword vm 1 0 (vreg 0),\n  v-load-dword 3 vm 1 0,\n",
       "  v-store-dword vm 1 0 (vreg 0),\n  v-load-dword 3 vm 1 4,\n")],
     ["own-code-wave-0", "own-code-interleave", "own-code-scoped"]),
    # The requests a kernel makes. The claims of `Examples.Checked` run each kernel on both memories, and
    # `Examples.Programs` and `Examples.Compiled` find that its code makes the same requests.
    (KERNELS, "own: lane 1 writes 0, as lane 0 does",
     [("  request (store 1 vm 0 1)\n", "  request (store 1 vm 0 0)\n")],
     ["own-scoped", "own-code-scoped"]),
    (KERNELS, "racy-atomic: the wave 0 adds 1 to the word at 1, not to the word at 0",
     [("_ ← if w == 0 then request (rmw 0 vm 0 (atom-add 1)) else pure 0",
       "_ ← if w == 0 then request (rmw 0 vm 1 (atom-add 1)) else pure 0")],
     ["racy-atomic-scoped", "racy-atomic-interleave"]),
    (KERNELS, "twice: past the barrier each wave reads its own word",
     [("  v ← request (load 0 lds (1 - w))\n", "  v ← request (load 0 lds w)\n")],
     ["twice-interleave", "twice-code-interleave"]),
    (KERNELS, "twice: the wave 0 writes the words at 0 and 1 of the share, not 2 and 3",
     [("  if w == 0 then carry 2 out else pure tt\n", "  if w == 0 then carry 0 out else pure tt\n")],
     ["twice-interleave", "twice-code-interleave"]),
    (KERNELS, "least: no wave is less than its own number, so no wave reports",
     [("  if blt w 1 then report out else pure tt\n", "  if blt 1 w then report out else pure tt\n")],
     ["least-interleave", "least-code-interleave"]),
    (KERNELS, "offset: the atomic goes to the word at 0, as the registers name it",
     [("  _ ← request (rmw 0 lds 1 (atom-add 1))\n", "  _ ← request (rmw 0 lds 0 (atom-add 1))\n")],
     ["offset-interleave", "offset-code-interleave"]),
    (KERNELS, "own-latest: the lane reads the word as its work-group was shown it, 5",
     [("  v ← request (load 0 vm 0)\n  request (store 0 vm out v)\n  request (fence system)\n\n-- The wave 1 writes 1",
       "  v ← pure 5\n  request (store 0 vm out v)\n  request (fence system)\n\n-- The wave 1 writes 1")],
     ["own-latest-scoped"]),
    (KERNELS, "share: the wave 1 reads the word at 1 of its share, which no wave wrote",
     [("  request (leave 0)\n  v ← request (load 0 lds 0)\n", "  request (leave 0)\n  v ← request (load 0 lds 1)\n")],
     ["share-pair-interleave", "share-pair-scoped"]),
    (KERNELS, "both: the wave 1 writes 8 to the share of its work-group",
     [("both out w = do\n  request (store 0 lds 0 7)\n", "both out w = do\n  request (store 0 lds 0 (7 + w))\n")],
     ["both-apart-interleave", "both-apart-scoped"]),
    (KERNELS, "clash-read: each wave reads before it comes to the barrier",
     [("  request (arrive 0)\n  request (leave 0)\n  v ← request (load 0 vm 0)\n  request (store 0 vm (1 + w) v)\n",
       "  v ← request (load 0 vm 0)\n  request (arrive 0)\n  request (leave 0)\n  request (store 0 vm (1 + w) v)\n")],
     ["clash-read-interleave", "clash-read-scoped"]),
    (KERNELS, "held: the wave 1 reads the word at 1, which no wave wrote",
     [("peek sp out = do\n  v ← request (load 0 sp 0)\n", "peek sp out = do\n  v ← request (load 0 sp 1)\n")],
     ["held-vm-apart-interleave", "held-vm-apart-scoped"]),
    (KERNELS, "lower: `sub` takes 4, not 3",
     [("  _ ← request (rmw 0 vm 10 (atom-sub 3))\n", "  _ ← request (rmw 0 vm 10 (atom-sub 4))\n")],
     ["atoms-interleave", "atoms-scoped"]),
    # What an instruction does. `Theory.Interp` says of each instruction what the interpreter does with it, for every
    # operand and every state (`*-show`), and of each lane's request where it goes; `Theory.Straight` says it of every
    # straight-line program for the one lane at work. So a change to an instruction is refused there, whatever kernel
    # is written, and by no kernel where none uses the instruction.
    (INTERP, "v_alu takes the operands the other way round",
     [("alu op (vsrc s a l) (vsrc s b l)) s))", "alu op (vsrc s b l) (vsrc s a l)) s))")],
     ["meaning-alu-rr", "meaning-alu-rs", "v-alu-show"]),
    (INTERP, "v_mov writes the next register",
     [("lanes-put n (λ l. vsrc s a l) s))", "lanes-put (suc n) (λ l. vsrc s a l) s))")],
     ["meaning-mov", "v-mov-show"]),
    (INTERP, "an instruction that asks nothing does not move the wave on",
     [("onward s = record s { pc = suc s.pc }", "onward s = record s { pc = s.pc }")],
     ["straight-cut"]),
    (INTERP, "s_fence asks nothing",
     [("meaning (s-fence scope) s = do\n  request (fence scope)\n  pure (onward s)",
       "meaning (s-fence scope) s = pure (onward s)")],
     ["meaning-show", "fence-show"]),
    (INTERP, "the run goes on from where the wave was, not from where the instruction left it",
     [("  t ← meaning i s\n  go t\n", "  t ← meaning i s\n  go s\n")],
     ["step-at-pure", "step-at-ask", "step-at-meaning"]),
    (INTERP, "s_endpgm does not end the kernel",
     [("ends (s-endpgm) = true", "ends (s-endpgm) = false")],
     ["run-end", "straight-cut"]),
    (INTERP, "s_alu takes the operands the other way round",
     [("alu (op-of op) (src s a) (src s b)) s))", "alu (op-of op) (src s b) (src s a)) s))")],
     ["alu-show"]),
    (INTERP, "s_alu leaves `scc` as it was",
     [(ALU_LINE, "pure (onward (put d (alu (op-of op) (src s a) (src s b)) s))")],
     ["alu-show"]),
    (INTERP, "s_and_b32 says in `scc` that its result is 0",
     [("flagged (nonzero (alu (op-of op) (src s a) (src s b)))",
       "flagged (if nonzero (alu (op-of op) (src s a) (src s b)) then false else true)")],
     ["alu-show"]),
    (INTERP, "s_mul_i32 sets `scc` to whether its result is 0",
     [("meaning (s-mul-i32 d a b) s = pure (onward (put d (alu mul (src s a) (src s b)) s))",
       "meaning (s-mul-i32 d a b) s =\n  pure (flagged (nonzero (alu mul (src s a) (src s b))) "
       "(onward (put d (alu mul (src s a) (src s b)) s)))")],
     ["mul-show"]),
    (INTERP, "s_add_u32 does not say that the sum carried",
     [("pure (flagged (carried (src s a) (src s b) 0) (onward (put d (add (src s a) (src s b)) s)))",
       "pure (flagged false (onward (put d (add (src s a) (src s b)) s)))")],
     ["add-show"]),
    (INTERP, "s_addc_u32 adds no carry in",
     [("  let c = if s.scc then 1 else 0 in\n", "  let c = if s.scc then 0 else 0 in\n")],
     ["addc-show"]),
    (INTERP, "s_mov_b32 writes nothing",
     [("meaning (s-mov-b32 d a) s = pure (onward (put d (src s a) s))", "meaning (s-mov-b32 d a) s = pure (onward s)")],
     ["mov-show"]),
    (INTERP, "s_cmp compares the operands the other way round",
     [("flagged (tested c (src s a) (src s b)) (onward s))", "flagged (tested c (src s b) (src s a)) (onward s))")],
     ["cmp-show", "least-code-wave-0"]),
    (INTERP, "s_cmp does not move the wave on",
     [("flagged (tested c (src s a) (src s b)) (onward s))", "flagged (tested c (src s a) (src s b)) s)")],
     ["cmp-show"]),
    (INTERP, "s_and_saveexec_b64 does not save EXEC",
     [("(put64 (dpair n) s.exec s))))", "s)))")],
     ["saveexec-show"]),
    (INTERP, "s_and_saveexec_b64 leaves EXEC as it was",
     [("let e = bit_and s.exec (src64 s a) in", "let e = s.exec in")],
     ["saveexec-show"]),
    (INTERP, "s_and_saveexec_b64 leaves `scc` as it was",
     [("pure (flagged (if e == 0 then false else true) (onward (put64 exec-to e ", "pure (onward (put64 exec-to e "),
      ("s.exec s))))", "s.exec s)))")],
     ["saveexec-show"]),
    (INTERP, "s_and_saveexec_b64 says in `scc` that no lane is left at work",
     [("(if e == 0 then false else true) (onward", "(if e == 0 then true else false) (onward")],
     ["saveexec-show"]),
    (INTERP, "s_mov_b64 writes nothing",
     [("meaning (s-mov-b64 d a) s = pure (onward (put64 d (src64 s a) s))", "meaning (s-mov-b64 d a) s = pure (onward s)")],
     ["mov64-vcc-show", "mov64-exec-show", "mov64-pair-show"]),
    (STATE, "s_mov_b64 to EXEC leaves the lanes at work as they were",
     [("put64 exec-to m s = record s { exec = m; live = active m }", "put64 exec-to m s = record s { exec = m }")],
     ["mov64-exec-show"]),
    (STATE, "s_mov_b64 to a pair of SGPRs writes the low word twice",
     [("put64 (dpair n) m s = record s { sgpr = set (set s.sgpr n (low m)) (suc n) (high m) }",
       "put64 (dpair n) m s = record s { sgpr = set (set s.sgpr n (low m)) (suc n) (low m) }")],
     ["mov64-pair-show"]),
    (STATE, "a pair of SGPRs read as one of 64 bits has its words the other way round",
     [("src64 s (spair n) = pair (get s.sgpr (suc n)) (get s.sgpr n)",
       "src64 s (spair n) = pair (get s.sgpr n) (get s.sgpr (suc n))")],
     ["src64-pair-show"]),
    (INTERP, "s_branch goes one past the instruction named",
     [("meaning (s-branch i) s = pure (record s { pc = i })", "meaning (s-branch i) s = pure (record s { pc = suc i })")],
     ["branch-show", "count-code-wave-1"]),
    (INTERP, "s_cbranch branches where the condition does not hold",
     [("meaning (s-cbranch c i) s = pure (if holds c s then record s { pc = i } else onward s)",
       "meaning (s-cbranch c i) s = pure (if holds c s then onward s else record s { pc = i })")],
     ["cbranch-show", "count-code-wave-0"]),
    (INTERP, "s_cbranch on SCC set branches where SCC is clear",
     [("holds scc1 s = s.scc\n", "holds scc1 s = if s.scc then false else true\n")],
     ["holds-scc1", "count-code-wave-0"]),
    (INTERP, "s_cbranch on VCC clear branches where VCC is set",
     [("holds vccz s = if s.vcc == 0 then true else false\n", "holds vccz s = if s.vcc == 0 then false else true\n")],
     ["holds-vccz"]),
    (INTERP, "s_cbranch on VCC set takes VCC for clear",
     [("holds vccnz s = if s.vcc == 0 then false else true\n", "holds vccnz s = if s.vcc == 0 then true else false\n")],
     ["holds-vccnz"]),
    # What the arithmetic of each kind is. `Theory.Interp` says of `s_alu` that it makes `Arith.salu` of its operands
    # and sets `scc` by `Arith.nonzero`, both said apart from the interpreter, so that `salu`, `nonzero` and the `Op`
    # that `op-of` names are held to it; and of `s_mul_i32` that it makes `Arith.alu` of its operands.
    (ARITH, "the arithmetic of s_and_b32 is `or`",
     [("salu s-and a b = w-and a b", "salu s-and a b = w-or a b")],
     ["alu-show"]),
    (ARITH, "the arithmetic of s_lshr_b32 shifts to the left",
     [("salu s-lshr a b = w-shr a b", "salu s-lshr a b = w-shl a b")],
     ["alu-show"]),
    (ARITH, "the arithmetic of s_mul_i32 is `add`",
     [("alu mul a b = w-mul a b", "alu mul a b = w-add a b")],
     ["mul-show"]),
    (ARITH, "`nonzero` says of 0 that it is not 0",
     [("nonzero a = if w-eq a 0 then false else true", "nonzero a = true")],
     ["nonzero-0"]),
    (ARITH, "`nonzero` says of 1 that it is 0",
     [("nonzero a = if w-eq a 0 then false else true", "nonzero a = false")],
     ["nonzero-1"]),
    (INSN, "op-of names v_add_u32 for s_and_b32",
     [("op-of and = and\n", "op-of and = add\n")],
     ["alu-show"]),
    (INSN, "op-of names v_lshl_b32 for s_lshr_b32",
     [("op-of lshr = lshr\n", "op-of lshr = lshl\n")],
     ["alu-show"]),
    (INTERP, "s_waitcnt does not move the wave on",
     [("meaning (s-waitcnt) s = pure (onward s)", "meaning (s-waitcnt) s = pure s")],
     ["waitcnt-show"]),
    (INTERP, "s_nop does not move the wave on",
     [("meaning (s-nop) s = pure (onward s)", "meaning (s-nop) s = pure s")],
     ["nop-show"]),
    (INTERP, "s_barrier does not count the phase",
     [("  pure (onward (record s { bar = suc s.bar }))", "  pure (onward s)")],
     ["barrier-show", "twice-code-wave-0", "twice-code-wave-1"]),
    (INTERP, "s_barrier asks to come, and not to go on",
     [("  request (arrive s.bar)\n  request (leave s.bar)\n", "  request (arrive s.bar)\n")],
     ["barrier-show", "count-code-wave-0"]),
    (INTERP, "s_barrier counts a phase too many",
     [("  pure (onward (record s { bar = suc s.bar }))", "  pure (onward (record s { bar = suc (suc s.bar) }))")],
     ["barrier-show", "twice-code-wave-0"]),
    (INTERP, "s_load_dwordx2 loads the first word twice",
     [("  w ← request (load 0 vm (suc x))\n", "  w ← request (load 0 vm x)\n")],
     ["loaddq-show"]),
    (INTERP, "s_load_dwordx2 puts the words the other way round",
     [("  pure (onward (put (sgpr (suc n)) w (put (sgpr n) v s))) ]",
       "  pure (onward (put (sgpr (suc n)) v (put (sgpr n) w s))) ]")],
     ["loaddq-show"]),
    (INTERP, "a lane's load goes to the next register",
     [("  load-lanes n sp a off rest (put-lane l n v s) ]", "  load-lanes n sp a off rest (put-lane l (suc n) v s) ]")],
     ["load-lanes-at", "load-one"]),
    (INTERP, "a lane's load goes to lane 0's register",
     [("  load-lanes n sp a off rest (put-lane l n v s) ]", "  load-lanes n sp a off rest (put-lane 0 n v s) ]")],
     ["load-lanes-at", "load-one", "own-code-wave-0"]),
    (INTERP, "a lane's store stores the word 0",
     [("  request (store l sp x (vsrc s b l))\n", "  request (store l sp x 0)\n")],
     ["store-lanes-at", "store-one"]),
    (INTERP, "an atomic answers the operand, not the word it found",
     [("  atomic-lanes n sp a off op b rest (put-lane l n v s) ]",
       "  atomic-lanes n sp a off op b rest (put-lane l n (vsrc s b l) s) ]")],
     ["atomic-lanes-at", "fetch-code-interleave", "fetch-code-scoped"]),
    (INTERP, "v_atomic ignores the offset",
     [("atomic-lanes n sp a off op b (l ∷ rest) s = elim (place (address s a off l)) [",
       "atomic-lanes n sp a off op b (l ∷ rest) s = elim (place (address s a 0 l)) [")],
     ["atomic-lanes-at", "offset-code-wave-0", "offset-code-wave-1"]),
    (INTERP, "v_add_co_u32 does not say that the sum carried",
     [("    vcc = mask (λ l. has s.exec l && carried (vsrc s a l) (vsrc s b l) 0) }))", "    vcc = 0 }))")],
     ["v-add-co-show"]),
    (INTERP, "v_addc_co_u32 adds no carry in",
     [("(λ l. add (add (vsrc s a l) (vsrc s b l)) (bit s.vcc l))", "(λ l. add (vsrc s a l) (vsrc s b l))")],
     ["v-addc-co-show"]),
    (INTERP, "v_cmp keeps EXEC as it was",
     [("  let kept = if x then bit_and s.exec bits else s.exec in", "  let kept = s.exec in")],
     ["v-cmp-show"]),
    (INTERP, "v_cndmask takes, for a lane where VCC is set, the first operand",
     [("lanes-put n (λ l. if has s.vcc l then vsrc s b l else vsrc s a l) s))",
       "lanes-put n (λ l. if has s.vcc l then vsrc s a l else vsrc s b l) s))")],
     ["v-cndmask-show"]),
    (INTERP, "v_readfirstlane_b32 reads lane 0",
     [("pure (onward (put (sgpr n) (lane s (first s.live) a) s))", "pure (onward (put (sgpr n) (lane s 0 a) s))")],
     ["v-readfirst-show"]),
    (STATE, "the two words of an address are taken the other way round",
     [("address s a off l = pair (lane s l (suc a)) (lane s l a) + off",
       "address s a off l = pair (lane s l a) (lane s l (suc a)) + off")],
     ["straight-cut"]),
    (STATE, "a word lies one past where it does: the word at 4 * x is x + 1",
     [("then some (x / 4) else none", "then some ((x + 4) / 4) else none")],
     ["place-four", "place-pair-four"]),
    (STATE, "a write to v[n] of a lane lands in the next register",
     [("put-lane l n v s = record s { vgpr = set s.vgpr (l, n) v }",
       "put-lane l n v s = record s { vgpr = set s.vgpr (l, suc n) v }")],
     ["lane-put-lane", "rel-put"]),
    (STATE, "a constant source reads 0",
     [("src s (k v) = v\n", "src s (k v) = 0\n")],
     ["src-scalar"]),
    # The fuel. The theorems about the kernels say what a run gives with fuel to spare; the first of these says nothing
    # was known of a run with none left, which the memory would have taken for a wave that had ended its kernel.
    (INTERP, "a wave that ran out of fuel has ended its kernel, quietly",
     [("run code zero s = stuck", "run code zero s = pure tt")],
     ["straight-cut"]),
    # What a wave enters with. `Theory.Entry` says of `entry` what it makes of every wave, work-group and width.
    (STATE, "SCC is set when the wave enters",
     [("eqNat, eqPair, false, if◌then◌else◌, none", "eqNat, eqPair, false, true, if◌then◌else◌, none"),
      ("  scc = false;", "  scc = true;")],
     ["entry-scc"]),
    (STATE, "EXEC is 1 when the wave enters, every lane still at work",
     [("  exec = 2 ^ n - 1;", "  exec = 1;")],
     ["entry-exec", "entry-marked"]),
    (STATE, "the lanes at work are those of the width, whatever EXEC says",
     [("  live = active (2 ^ n - 1);\n", "  live = active 1;\n")],
     ["entry-live", "entry-marked"]),
    (STATE, "a wave enters at the first instruction past the first",
     [("entry w g n = record {\n  pc = 0;", "entry w g n = record {\n  pc = 1;")],
     ["entry-pc", "count-code-wave-0"]),
    (STATE, "a wave enters in phase 1",
     [("  bar = 0 }", "  bar = 1 }")],
     ["entry-bar", "count-code-wave-0"]),
    (STATE, "s[6] holds 0, whatever the work-group is",
     [("sgpr = ofFn (λ r. if r == 6 then g else 0);", "sgpr = ofFn (λ r. 0);")],
     ["entry-word", "entry-src"]),
    (STATE, "s[5] holds the work-group, not s[6]",
     [("sgpr = ofFn (λ r. if r == 6 then g else 0);", "sgpr = ofFn (λ r. if r == 5 then g else 0);")],
     ["entry-word", "entry-src"]),
    (STATE, "v[0] of a lane holds 0, not the lane's work-item id",
     [("vgpr = ofFn (λ p. if p.1 == 0 then 64 * w + p.0 else 0);", "vgpr = ofFn (λ p. 0);")],
     ["entry-lane", "own-code-wave-0"]),
    (STATE, "v[0] of a lane holds its work-item id without the lane",
     [("vgpr = ofFn (λ p. if p.1 == 0 then 64 * w + p.0 else 0);", "vgpr = ofFn (λ p. if p.1 == 0 then 64 * w else 0);")],
     ["entry-lane", "own-code-wave-0"]),
    (STATE, "v[0] of a lane holds the lane, not its work-item id",
     [("vgpr = ofFn (λ p. if p.1 == 0 then 64 * w + p.0 else 0);", "vgpr = ofFn (λ p. if p.1 == 0 then p.0 else 0);")],
     ["entry-lane", "run-sb-code"]),
    # What an atomic makes of a word. `Examples.Atoms` says of each.
    (EVENT, "an atomic `add` subtracts",
     [("applied (add v) old = w-add old v", "applied (add v) old = w-sub old v")],
     ["add-takes", "count-interleave"]),
    (EVENT, "an atomic `sub` adds",
     [("applied (sub v) old = w-sub old v", "applied (sub v) old = w-add old v")],
     ["sub-takes", "minus-borrows", "atoms-interleave"]),
    (EVENT, "`minimum` and `maximum` are swapped",
     [("applied (minimum v) old = min old v\napplied (maximum v) old = max old v",
       "applied (minimum v) old = max old v\napplied (maximum v) old = min old v")],
     ["min-takes", "max-takes", "atoms-interleave"]),
    (EVENT, "`minimum` keeps the word",
     [("applied (minimum v) old = min old v", "applied (minimum v) old = old")],
     ["min-takes", "atoms-interleave"]),
    (EVENT, "`maximum` makes the word its own, be it less or more",
     [("applied (maximum v) old = max old v", "applied (maximum v) old = v")],
     ["max-keeps", "atoms-interleave"]),
    (EVENT, "`swap` keeps the old word",
     [("applied (swap v) _ = v", "applied (swap v) old = old")],
     ["swap-puts"]),
    (EVENT, "`cmpswap` puts its word there whatever was there",
     [("applied (cmpswap c v) old = if w-eq old c then v else old", "applied (cmpswap c v) old = v")],
     ["cmpswap-keeps"]),
    (EVENT, "`cmpswap` never puts its word there",
     [("applied (cmpswap c v) old = if w-eq old c then v else old", "applied (cmpswap c v) old = old")],
     ["cmpswap-takes"]),
    (EVENT, "`and` is `or`",
     [("applied (and v) old = w-and old v", "applied (and v) old = w-or old v")],
     ["and-masks"]),
    (EVENT, "`or` is `and`",
     [("applied (or v) old = w-or old v", "applied (or v) old = w-and old v")],
     ["or-sets"]),
    (EVENT, "`xor` is `or`",
     [("applied (xor v) old = w-xor old v", "applied (xor v) old = w-or old v")],
     ["xor-flips"]),
    # The interleaving memory. What it answers is what the computed claims of `Examples.Checked` and
    # `Examples.Compiled` run it for.
    (INTER, "a store lands nowhere",
     [(STORE_I, "i-ask L a (store l sp x v) s = some (tt, s)")],
     ["plain-interleave", "sb-interleave"]),
    (INTER, "a load answers 0",
     [(LOAD_I, "i-ask L a (load l sp x) s = some (0, s)")],
     ["sb-interleave", "vadd-interleave"]),
    (INTER, "a fence is refused",
     [("i-ask L a (fence scope) s = some (tt, s)", "i-ask L a (fence scope) s = none")],
     ["vadd-ends", "fetch-interleave"]),
    (INTER, "the memory shows nothing at the end",
     [("    image = λ s. [ s.mem ];", "    image = λ s. [];")],
     ["plain-interleave", "vadd-scoped"]),
    (INTER, "the barrier never opens",
     [("  i-came L a k s (w, true) = record s { barrier = opens L k a w }",
       "  i-came L a k s (w, true) = record s { barrier = w }")],
     ["lds-sum-interleave", "count-interleave"]),
    (INTER, "a wave may leave a barrier it never came to",
     [("i-ask L a (leave k) s = if get s.barrier.passed a == suc k then some (tt, s) else none",
       "i-ask L a (leave k) s = some (tt, s)")],
     ["lds-sum-interleave", "count-interleave"]),
    (INTER, "an atomic adds nothing",
     [(ATOM_I, "    some (old, s)")],
     ["count-interleave", "fetch-interleave"]),
    (INTER, "an atomic answers the new word, not the old",
     [(ATOM_I, "    some (applied op old, record s { mem = put (L.group a) sp x (applied op old) s.mem })")],
     ["fetch-interleave"]),
    (INTER, "a wave reads the share of the work-group 0, not that of its own",
     [(LOAD_I, "i-ask L a (load l sp x) s = some (get (words 0 sp s.mem) x, s)")],
     ["share-apart-interleave"]),
    (INTER, "what a wave writes to the share goes to the share of the work-group 0",
     [(STORE_I, "i-ask L a (store l sp x v) s = some (tt, record s { mem = put 0 sp x v s.mem })")],
     ["both-apart-interleave"]),
    (INTER, "the store of 715 is never answered once 11 has landed: the orders of `vadd` that store that way round do not end",
     [(STORE_I,
       "i-ask L a (store l sp x v) s =\n"
       "    if v == 715 then (if get s.mem.vm 100 == 11 then none else some (tt, record s { mem = put (L.group a) sp x v s.mem }))\n"
       "    else some (tt, record s { mem = put (L.group a) sp x v s.mem })")],
     ["vadd-ends", "vadd-code-ends"]),
    # The memory with scopes. `Examples.Asks` asks of it what no kernel asks; the kernels `plain`, `clash` and `fetch`
    # are there for the writes it holds back to the end and for what an atomic answers; `own`, `own-latest` and
    # `racy-atomic` for what a lane finds of its own writes, of the other lanes', and of other waves'.
    (SCOPED, "a fence of system scope shows nothing",
     [("  s-ask L a (fence system) s = List.map (λ t. (tt, t)) (publishes L a (show L a s))",
       "  s-ask L a (fence system) s = [ (tt, s) ]")],
     ["system-fence-shows", "sb-scoped"]),
    (SCOPED, "a fence of system scope shows the wave's writes to its work-group only",
     [("  s-ask L a (fence system) s = List.map (λ t. (tt, t)) (publishes L a (show L a s))",
       "  s-ask L a (fence system) s = [ (tt, show L a s) ]")],
     ["system-fence-shows", "vadd-scoped"]),
    (SCOPED, "a fence of work-group scope shows nothing",
     [("  s-ask L a (fence workgroup) s = [ (tt, show L a s) ]", "  s-ask L a (fence workgroup) s = [ (tt, s) ]")],
     ["wg-fence-shows"]),
    (SCOPED, "a fence of work-group scope shows the wave's writes to every wave",
     [("  s-ask L a (fence workgroup) s = [ (tt, show L a s) ]",
       "  s-ask L a (fence workgroup) s = List.map (λ t. (tt, t)) (publishes L a (show L a s))")],
     ["wg-fence-shows", "sighting-stays"]),
    (SCOPED, "a barrier that opens shows nothing",
     [("  s-came L a k s (w, true) = List.foldl (λ t c. show L c t) (record s { barrier = opens L k a w }) (mates L a)",
       "  s-came L a k s (w, true) = record s { barrier = opens L k a w }")],
     ["lds-sum-scoped"]),
    (SCOPED, "no write makes its way by itself: a load finds only what it is shown",
     [("    List.flatMap (λ d. List.flatMap (λ c. if d == a && c == l then [] else\n"
       "      List.flatMap (λ p. List.map (λ t. (p.0, t)) (departed L a d c p.1 p.2 s)) (departures sp x (get s.buf (d, c))))\n"
       "      (get s.pend d)) (reach L a sp)",
       "    []")],
     ["sb-scoped", "lds-racy-scoped", "own-scoped"]),
    (SCOPED, "what another work-group has been shown goes to no one: a load does not find it",
     [("  logged L a vm x s =\n"
       "    List.flatMap (λ d. elim (first vm x (shown (L.group d) s)) [ none ↦ [] | some v ↦\n"
       "      List.map (λ t. (get (words (L.group a) vm t.glob) x, t)) (List.flatMap (publishes L a) (publishes L d s)) ]) (others L a)",
       "  logged L a vm x s = []")],
     ["other-group-may-see"]),
    (SCOPED, "a write that makes its way is shown to every wave, whatever the work-group of the wave that finds it",
     [("    if L.group d == L.group a then [ shown ] else List.flatMap (publishes L a) (publishes L d shown)",
       "    List.flatMap (publishes L a) (publishes L d shown)")],
     ["sighting-stays"]),
    (SCOPED, "the store buffer is the wave's, not the lane's",
     [("    buf = set s.buf (a, l) (w ∷ get s.buf (a, l));\n"
       "    pend = lanes-keeping a l (get s.buf (a, l)) (w ∷ get s.buf (a, l)) s.pend }",
       "    buf = set s.buf (a, 0) (w ∷ get s.buf (a, 0));\n"
       "    pend = lanes-keeping a l (get s.buf (a, 0)) (w ∷ get s.buf (a, 0)) s.pend }")],
     ["own-scoped"]),
    (SCOPED, "a lane's held writes are kept oldest first, and read so",
     [("    buf = set s.buf (a, l) (w ∷ get s.buf (a, l));", "    buf = set s.buf (a, l) (get s.buf (a, l) ++ [ w ]);")],
     ["own-latest-scoped"]),
    (SCOPED, "the other lanes of a wave cannot see what its lane wrote",
     [("if d == a && c == l then [] else", "if d == a then [] else")],
     ["own-scoped"]),
    (SCOPED, "a lane reads what its work-group has been shown before its own writes",
     [("    elim (first sp x (get s.buf (a, l))) [\n"
       "      some v ↦ v\n"
       "      | none ↦ elim (first sp x (shown (L.group a) s)) [ some v ↦ v | none ↦ get (words (L.group a) sp s.glob) x ] ]",
       "    elim (first sp x (shown (L.group a) s)) [\n"
       "      some v ↦ v\n"
       "      | none ↦ elim (first sp x (get s.buf (a, l))) [ some v ↦ v | none ↦ get (words (L.group a) sp s.glob) x ] ]")],
     ["own-latest-scoped"]),
    (SCOPED, "a store is shown to its work-group at once",
     [(STORE_S, STORE_S.replace(WRITE_S, "show L a (%s)" % WRITE_S))],
     ["sb-scoped", "own-scoped"]),
    (SCOPED, "a wave's own write is not the first thing its lane reads",
     [("  s-read L a l sp x s =\n    elim (first sp x (get s.buf (a, l))) [\n      some v ↦ v\n      | none ↦",
       "  s-read L a l sp x s =\n    elim (none) [\n      some v ↦ v\n      | none ↦")],
     ["lds-sum-scoped", "lds-racy-scoped", "own-scoped"]),
    (SCOPED, "an atomic that shows what its wave wrote shows it to no one",
     [("    List.map (λ t. (old, record t { glob = put (L.group a) sp x (applied op old) t.glob })) (publishes L a (show L a s))",
       "    List.map (λ t. (old, record t { glob = put (L.group a) sp x (applied op old) t.glob })) [ s ]")],
     ["atomic-may-show", "atomic-way-may-show"]),
    (SCOPED, "an atomic always shows what its wave wrote first",
     [("      ++ List.map (λ p. quiet L a l sp x op p.0 p.1) ((s-read L a l sp x s, s) ∷ ways)",
       "      ++ []")],
     ["atomic-may-hold"]),
    (SCOPED, "an atomic that shows nothing is offered where another lane's write is on its way only",
     [("      ++ List.map (λ p. quiet L a l sp x op p.0 p.1) ((s-read L a l sp x s, s) ∷ ways)",
       "      ++ List.map (λ p. quiet L a l sp x op p.0 p.1) ways")],
     ["atomic-may-hold"]),
    (SCOPED, "an atomic finds no write of another lane that is still on its way",
     [("    let ways = sighted L a l sp x s ++ logged L a sp x s in",
       "    let ways = List.filter (λ p. false) (sighted L a l sp x s ++ logged L a sp x s) in")],
     ["racy-atomic-scoped"]),
    (SCOPED, "an atomic that finds another lane's write on its way never shows what its wave wrote",
     [("      ++ List.flatMap (λ p. landed L a sp x op p.0 p.1) ways",
       "      ++ List.filter (λ p. false) (List.flatMap (λ p. landed L a sp x op p.0 p.1) ways)")],
     ["atomic-way-may-show"]),
    (SCOPED, "an atomic answers the new word, not the old",
     [("    List.map (λ t. (old, record t { glob = put (L.group a) sp x (applied op old) t.glob })) (publishes L a (show L a s))",
       "    List.map (λ t. (applied op old, record t { glob = put (L.group a) sp x (applied op old) t.glob })) (publishes L a (show L a s))")],
     ["fetch-scoped"]),
    (SCOPED, "the memory at the end drops what was still held back",
     [("    combines (List.flatMap (λ a. of-wave a (held a s)) L.waves\n"
       "      ++ List.flatMap (λ d. get s.gimg (L.group d)) (firsts L.waves)) s.glob",
       "    [ s.glob ]")],
     ["plain-scoped", "clash-scoped", "plain-code-scoped"]),
    (SCOPED, "a write a wave still holds when its kernel ends may never land",
     [("  combines ps m = settles (heads ps) m", "  combines ps m = settles (heads ps) m ++ [ m ]")],
     ["plain-scoped", "clash-scoped", "plain-code-scoped"]),
    (SCOPED, "the writes still held back land in one order only",
     [("      ++ (if List.any ps (λ q. at-same p q) then settles-with done ps m else [])",
       "      ++ []")],
     ["clash-scoped", "clash-read-scoped"]),
    (SCOPED, "a lane reads the share of the work-group 0 where it holds and has been shown nothing of the place",
     [("| none ↦ get (words (L.group a) sp s.glob) x ] ]",
       "| none ↦ get (words 0 sp s.glob) x ] ]")],
     ["share-apart-scoped"]),
    (SCOPED, "what a lane writes to the share is kept for the share of the work-group 0",
     [(STORE_S, STORE_S.replace("group = L.group a;", "group = 0;"))],
     ["both-apart-scoped"]),
    (SCOPED, "what a lane writes to the share is shown for the share of the work-group 0",
     [("  show L a s = record s {\n    gimg = set s.gimg (L.group a) (of-wave a (held a s) ++ get s.gimg (L.group a));",
       "  show L a s = record s {\n    gimg = set s.gimg 0 (of-wave a (held a s) ++ get s.gimg 0);")],
     ["both-apart-scoped"]),
    (SCOPED, "what a work-group has been shown of its share may make its way to a wave of another work-group",
     [("  logged L a lds x s = []",
       "  logged L a lds x s =\n"
       "    List.flatMap (λ d. elim (first lds x (shown (L.group d) s)) [ none ↦ [] | some v ↦ [ (v, s) ] ]) (others L a)")],
     ["share-apart-scoped"]),
    (SCOPED, "a lane's writes to one place land in any order at the end",
     [("  heads (p ∷ ps) = p ∷ List.filter (λ q. if p.0 == q.0 && p.1.lane == q.1.lane && at-same p q then false else true) (heads ps)",
       "  heads (p ∷ ps) = p ∷ heads ps")],
     ["latest-scoped"]),
    (SCOPED, "a lane reads one word of the several its work-group has been shown at a place",
     [("    List.map (λ p. p.1.val) (List.filter (λ p. way-kept L a l sp x s p) (heads-at sp x (get s.gimg (L.group a))))",
       "    []")],
     ["clash-read-scoped"]),
    (SCOPED, "a lane reads its own older word back where it has written the place since",
     [("    else if p.0 == a && p.1.lane == l then (if holds-at a l sp x s then false else true) else true",
       "    else true")],
     ["own-latest-scoped"]),
    (SCOPED, "every place of a space is taken for one",
     [("  at-same p q = p.1.space == q.1.space && p.1.at == q.1.at", "  at-same p q = p.1.space == q.1.space")],
     ["twice-scoped", "twice-code-scoped"]),
    (SCOPED, "a write of a lane makes its way past an older one of the lane to the place",
     [("    List.map (λ p. (p.0, w ∷ p.1, p.2)) (departures sp x ws)\n"
       "    ++ (if w.space == sp && w.at == x\n"
       "        then [ (w.val, dropping sp x ws, w ∷ List.filter (λ u. if u.space == sp && u.at == x then true else false) ws) ]\n"
       "        else [])",
       "    (if w.space == sp && w.at == x then [ (w.val, ws, [ w ]) ] else [])\n"
       "    ++ List.map (λ p. (p.0, w ∷ p.1, w ∷ p.2)) (departures sp x ws)")],
     ["in-turn-scoped"]),
    (SCOPED, "what a wave wrote before it was shown last lands after what it wrote since",
     [("    gimg = set s.gimg (L.group a) (of-wave a (held a s) ++ get s.gimg (L.group a));",
       "    gimg = set s.gimg (L.group a) (get s.gimg (L.group a) ++ of-wave a (held a s));")],
     ["own-latest-scoped"]),
    (SCOPED, "what a wave of another work-group still holds of its share may make its way to a lane",
     [("  reach L a lds = mates L a", "  reach L a lds = L.waves")],
     ["held-lds-apart-scoped"]),
    (SCOPED, "what a wave of another work-group still holds of device memory is kept from making its way to a lane",
     [("  reach L a vm = L.waves", "  reach L a vm = mates L a")],
     ["held-vm-apart-scoped"]),
    (SCOPED, "the store of 715 is never answered once 11 has landed, as above on the memory with scopes",
     [(STORE_S,
       "  s-ask L a (store l sp x v) s =\n"
       "    if v == 715 && get s.glob.vm 100 == 11 then [] else\n"
       "    [ (tt, %s ]" % WRITE_S)],
     ["vadd-scoped-ends", "vadd-code-scoped-ends"]),
    # How a launch runs. A wave that cannot go on is not one that has ended its kernel: `Examples.Checked` and
    # `Examples.Compiled` launch one such wave beside one that has ended, and `Theory.Lost` proves a run stuck.
    (RUNNING, "where no wave can go on, the memory is shown though a wave has not ended",
     [("  halt s = if done s then List.map (λ m. inl m) (M.image s.mem) else [ inr s ]",
       "  halt s = List.map (λ m. inl m) (M.image s.mem)")],
     ["half-interleave-ends", "half-interleave-shows", "lost-code-interleave-shows"]),
    (RUNNING, "a wave that cannot go on counts as having ended its kernel",
     [("ended stuck = false", "ended stuck = true")],
     ["half-interleave-ends", "half-scoped-shows"]),
    (RUNNING, "a wave that asks is as one that has ended its kernel, for `done`",
     [("  done s = List.all s.launch.waves (λ a. ended (get s.work a))", "  done s = true")],
     ["half-interleave-ends", "half-scoped-ends"]),
    (RUNNING, "`all-ended` asks whether no wave waits for good, not whether every run has ended",
     [("  all-ended fuel s = List.all (levels fuel [ inr s ]) (λ r. elim r [ inl _ ↦ true | inr _ ↦ false ])",
       "  all-ended fuel s = List.all (levels fuel [ inr s ]) (λ r. elim r [ inl _ ↦ true | inr t ↦ done t ])")],
     ["none-ended"]),
    (RUNNING, "a request a wave makes changes nothing of its work",
     [("ask e k ↦ List.map (λ p. record s { mem = p.1; work = set s.work a (k p.0) }) (M.ask s.launch a e s.mem) ]",
       "ask e k ↦ List.map (λ p. record s { mem = p.1 }) (M.ask s.launch a e s.mem) ]")],
     ["vadd-ends", "vadd-interleave"]),
    (RUNNING, "the launch stops answering a wave once the first wave has ended its kernel: the orders in which that wave ends first do not end",
     [("ask e k ↦ List.map (λ p. record s { mem = p.1; work = set s.work a (k p.0) }) (M.ask s.launch a e s.mem) ]",
       "ask e k ↦ if elim s.launch.waves [ [] ↦ false | b ∷ _ ↦ ended (get s.work b) ] then [] else\n"
       "      List.map (λ p. record s { mem = p.1; work = set s.work a (k p.0) }) (M.ask s.launch a e s.mem) ]")],
     ["sb-interleave-ends", "plain-interleave-ends", "vadd-ends"]),
    # The waves of a work-group, and their barrier.
    (WAVES, "the barrier opens as soon as one wave of the work-group has come",
     [("    (w, all-wait L k a w)", "    (w, get w.waiting a == some k)")],
     ["lds-sum-interleave", "count-interleave", "lds-sum-scoped", "count-scoped"]),
    (WAVES, "a wave that passes a barrier stays in its phase",
     [("passed = set c.passed w (suc k) }) b (mates L a)", "passed = c.passed }) b (mates L a)")],
     ["lds-sum-interleave", "count-interleave"]),
    (WAVES, "the work-group of a wave is the wave alone",
     [("  mates L a = List.filter (λ b. L.group b == L.group a) L.waves",
       "  mates L a = List.filter (λ b. b == a) L.waves")],
     ["lds-sum-interleave", "count-scoped"]),
    (WAVES, "every wave is of the work-group of a wave, for what may make its way to it",
     [("  mates L a = List.filter (λ b. L.group b == L.group a) L.waves",
       "  mates L a = List.filter (λ b. b == b) L.waves")],
     ["held-lds-apart-scoped"]),
    # The words of the two memories, and the share of each work-group.
    (MEM, "a write to the share lands in device memory",
     [(PUT_S, "put g lds x v m = record m { vm = set m.vm x v }")],
     ["lds-sum-interleave", "count-interleave", "fetch-interleave"]),
    (MEM, "the words of device memory are the share's",
     [("words _ vm m = m.vm", "words _ vm m = get m.lds 0")],
     ["vadd-interleave", "system-fence-shows"]),
    (MEM, "the share of every work-group is that of the work-group 0",
     [("words g lds m = get m.lds g", "words g lds m = get m.lds 0")],
     ["share-apart-interleave", "share-apart-scoped"]),
    (MEM, "every write to the share lands in the share of the work-group 0",
     [(PUT_S, "put g lds x v m = record m { lds = set m.lds 0 (set (get m.lds 0) x v) }")],
     ["both-apart-interleave", "both-apart-scoped"]),
    (MEM, "no write is found where it was written: `first` finds nothing",
     [("first s x (w ∷ rest) = if w.space == s && w.at == x then some w.val else first s x rest",
       "first s x (w ∷ rest) = first s x rest")],
     ["wg-fence-shows", "other-group-may-see", "lds-sum-scoped"]),
    # The measures the claims of `Checked` are written with. `Examples.Measures` says of each what it is on lists that
    # tell it apart; the claims of `Checked` all stand under each of these, as they ask for true of lists that are
    # alike.
    (CHECKED, "`within` is always true",
     [("within ss ts = List.all ss (λ s. List.any ts (λ t. s == t))", "within ss ts = true")],
     ["within-apart", "within-more"]),
    (CHECKED, "`within` asks whether any one of the first lists is among the second",
     [("within ss ts = List.all ss (λ s. List.any ts (λ t. s == t))", "within ss ts = List.any ss (λ s. List.any ts (λ t. s == t))")],
     ["within-more", "within-swapped"]),
    (CHECKED, "`within` asks it of the lists the other way round",
     [("within ss ts = List.all ss (λ s. List.any ts (λ t. s == t))", "within ss ts = List.all ts (λ s. List.any ss (λ t. s == t))")],
     ["within-more", "within-swapped"]),
    (CHECKED, "`within` finds a list in the second whatever its words",
     [("within ss ts = List.all ss (λ s. List.any ts (λ t. s == t))", "within ss ts = List.all ss (λ s. List.any ts (λ t. true))")],
     ["within-apart"]),
    (CHECKED, "`alike` is one way only",
     [("alike ss ts = within ss ts && within ts ss", "alike ss ts = within ss ts")],
     ["alike-one-way"]),
    (CHECKED, "`alike` is the other way only",
     [("alike ss ts = within ss ts && within ts ss", "alike ss ts = within ts ss")],
     ["alike-other-way"]),
    (CHECKED, "`alike` is either way",
     [("alike ss ts = within ss ts && within ts ss", "alike ss ts = if within ss ts then true else within ts ss")],
     ["alike-one-way", "alike-other-way"]),
    (CHECKED, "`alike` is always true",
     [("alike ss ts = within ss ts && within ts ss", "alike ss ts = true")],
     ["alike-apart"]),
    (CHECKED, "`alike` asks only whether the first is within the second, and finds it so whatever the lists",
     [("alike ss ts = within ss ts && within ts ss", "alike ss ts = true && within ss ts")],
     ["alike-one-way"]),
    (CHECKED, "the words at no cells are one word, 0",
     [("snap cells m = List.map (λ x. get m.vm x) cells",
       "snap cells m = elim cells [ [] ↦ [ 0 ] | cs ↦ List.map (λ x. get m.vm x) cs ]")],
     ["snap-none"]),
]


def run(exe, lib):
    # From the folder of the copy, with the copy for the target: as `antt check Dcu` does in the tree, the checker then
    # checks the copy and what it reaches of its mounts, and not each mount whole.
    #
    # A run that ends with another status than 0 to 3, which are the checker's, gave no verdict: it died, of a fault of
    # its own. It is made again, at most `TRIES` times, and what it gives is the last verdict or the last status. Such
    # a run is never taken for a refusal: the mutation whose run keeps dying is said so, and counts against the tree.
    p = None
    for attempt in range(1, TRIES + 1):
        p = subprocess.run([exe, "check", "--no-cache", "Dcu"], cwd=lib, env=dict(os.environ, TERM="dumb"),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode in (0, 1, 2, 3):
            break
        print("      no verdict: the checker ended with the status %d%s" % (
            p.returncode, ", run again" if attempt < TRIES else ", %d times: given up" % TRIES))
    out = [l for l in (p.stdout + p.stderr).splitlines() if l.strip()]
    refused = []
    for l in out:
        if ".antt:" in l and " in `" in l:
            at, name = l.split(".antt:")[0].replace("\\", "/") + ".antt", l.split(" in `")[1].split("`")[0]
            if "declaration(s)" not in l and (at, name) not in refused:
                refused.append((at, name))
    last = [l for l in out if "library checked together" in l]
    return p.returncode, refused, (last[-1] if last else (out[-1] if out else ""))


def tail(summary):
    # What the checker summed up, from the word `library` on where it says so.
    i = summary.find("library `")
    return summary[i:][-150:] if i >= 0 else summary[-150:]


def main():
    # The titles carry characters that a console of the system's code page cannot print.
    sys.stdout.reconfigure(errors="replace")
    exe = os.environ.get("ANTT", "antt")
    tmp = tempfile.mkdtemp(prefix="dcu-negative-")
    lib, src = os.path.join(tmp, "antt"), os.path.join(tmp, "src")
    ok = True
    try:
        shutil.copytree(os.path.join(antt_dir, "Dcu"), os.path.join(lib, "Dcu"))
        os.makedirs(src)
        io.open(os.path.join(src, "Lib.antt"), "w", encoding="utf-8", newline="").write("")
        project = json.load(io.open(os.path.join(antt_dir, "antt-project.json"), encoding="utf-8"))
        for name in ("X86", "std", "native"):
            project["mounts"][name] = path(os.path.join(antt_dir, project["mounts"][name]))
        io.open(os.path.join(lib, "antt-project.json"), "w", encoding="utf-8", newline="").write(
            json.dumps(project, indent=2) + "\n")
        io.open(os.path.join(tmp, "antt-project.json"), "w", encoding="utf-8", newline="").write(json.dumps({
            "name": "Negative", "src": "src",
            "mounts": {"Dcu": path(lib), "X86": project["mounts"]["X86"], "std": project["mounts"]["std"],
                       "native": project["mounts"]["native"]},
            "native-extensions": project["native-extensions"]}, indent=2) + "\n")
        originals = {f: io.open(os.path.join(lib, "Dcu", f), encoding="utf-8", newline="").read()
                     for f in {m[0] for m in mutations}}
        rc, refused, summary = run(exe, lib)
        print("as the tree: exit=%d %s" % (rc, tail(summary)))
        tree_ok = rc == 0
        ok = tree_ok
        caught_n, died = 0, 0
        for f, title, edits, expected in mutations:
            text = originals[f]
            for a, b in edits:
                if text.count(a) != 1:
                    print("CANNOT APPLY  %s: %d occurrences of %r" % (title, text.count(a), a[:50]))
                    ok = False
                    break
                text = text.replace(a, b)
            else:
                io.open(os.path.join(lib, "Dcu", f), "w", encoding="utf-8", newline="").write(text)
                rc, refused, summary = run(exe, lib)
                names = [n for _, n in refused]
                # Caught where a claim or a theorem is refused, and with nothing refused in the file that was changed.
                caught = (rc != 0 and any(n in names for n in expected)
                          and not any(at == "Dcu/" + f for at, _ in refused))
                if rc not in (0, 1, 2, 3):
                    died += 1
                    ok = False
                else:
                    ok = ok and caught
                caught_n = caught_n + (1 if caught else 0)
                others = [n for n in names if n not in expected]
                if not caught:
                    print("      refused: %s" % (", ".join(("%s (in the file changed)" % n) if at == "Dcu/" + f else n
                                                           for at, n in refused) or "nothing"))
                print("%s  %s\n      exit=%d; refused where expected: %s; besides, %d more (computed claims, and what stands on these)" % (
                    "NO VERDICT" if rc not in (0, 1, 2, 3) else "REFUSED " if caught else "ACCEPTED", title, rc,
                    ", ".join([n for n in names if n in expected]) or "none", len(others)))
                io.open(os.path.join(lib, "Dcu", f), "w", encoding="utf-8", newline="").write(originals[f])
        rc, refused, summary = run(exe, lib)
        tree_ok = tree_ok and rc == 0
        ok = ok and rc == 0
        print("restored: exit=%d %s" % (rc, tail(summary)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d of %d mutations refused; %d run(s) without a verdict after %d tries; the tree%s checks clean" % (
        caught_n, len(mutations), died, TRIES, "" if tree_ok else " does not"))
    print("ALL GOOD" if ok else "SOMETHING WRONG")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
