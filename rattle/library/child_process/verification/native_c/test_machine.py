#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Focused regressions for the rejecting decoder and proof-result boundary.

Requires an actual baseline ELF for metadata. Tiny replacement instruction
sequences test interpreter semantics only; they are never production evidence.
The production semantic controls live in check.py --negative-controls.
"""
import argparse
import os
from pathlib import Path
import shutil
from struct import pack_into
import unittest

import check
from machine import Image, Proof, eq


class PushStackPointerProof(Proof):
    def finish(self, state):
        self.goal("push_rsp_value", eq(state.registers["rax"], self.inputs["rsp"]), state)
        super().finish(state)


class NativeMachineRegression(unittest.TestCase):
    image = None
    solver = None

    def body(self, sequence):
        _, original, offset = self.image.function("rt_child_release", ".text")
        code = bytes.fromhex(sequence)
        self.assertLessEqual(len(code), len(original))
        raw = bytearray(self.image.raw)
        raw[offset:offset+len(original)] = code + b"\x90"*(len(original)-len(code))
        return Image(bytes(raw))

    def prove_group(self, proof, group):
        answers, _ = check.solve(proof.build().query(group=group), self.solver, 30)
        self.assertEqual(answers, ["sat", "unsat"])

    def test_push_rsp_uses_value_before_decrement(self):
        # push rsp; pop rax; ret. PUSH RSP's data is the old RSP.
        proof = PushStackPointerProof(self.body("5458c3"), "rt_child_release", "entry")
        self.prove_group(proof, "push_rsp_value")

    def test_pop_rsp_does_not_increment_loaded_value(self):
        # mov rax,rsp; push rax; pop rsp; ret. The loaded RSP wins over the increment.
        proof = Proof(self.body("4889e0505cc3"), "rt_child_release", "entry")
        self.prove_group(proof, "return_abi")

    def release_branch(self, cycle):
        _, data, _ = self.image.function("rt_child_release", ".text")
        prefix = bytes.fromhex("85ff79")
        self.assertEqual(data.count(prefix), 1)
        disp = data[data.index(prefix)+3]
        self.assertIn(disp, (4,8))
        return check.changed_function(self.image,"rt_child_release",
                                      f"85ff79{disp:02x}", f"85ff79{252 if cycle else disp+1:02x}")

    def test_branch_into_operand_is_rejected(self):
        changed = self.release_branch(False)
        with self.assertRaisesRegex(ValueError,"branch into undecoded bytes"):
            Proof(Image(changed),"rt_child_release","entry").build()

    def test_unaccounted_cycle_is_rejected(self):
        changed = self.release_branch(True)
        with self.assertRaisesRegex(ValueError,"cycle not covered"):
            Proof(Image(changed),"rt_child_release","entry").build()

    def test_status_pointer_overlaps_saved_register(self):
        # Both candidates put saved RBX at frame offset 16.
        proof = Proof(self.image, "rt_child_wait", "entry")
        before = "488d6c24" + ("0c" if proof.plain_frame else "04")
        raw = check.changed_function(self.image,"rt_child_wait",before,"488d6c2410")
        altered = Proof(Image(raw), "rt_child_wait", "entry").build()
        answers, _ = check.solve(altered.query(group="loop_invariant"), self.solver, 30)
        self.assertEqual(answers, ["sat", "sat"])

    def test_wrong_status_read_offset(self):
        # Keep the waitpid pointer correct and load the other candidate's slot.
        proof = Proof(self.image, "rt_child_wait", "iteration")
        before, after = ("0c","04") if proof.plain_frame else ("04","0c")
        raw = check.changed_function(self.image,"rt_child_wait","8b5424"+before,"8b5424"+after)
        altered = Proof(Image(raw), "rt_child_wait", "iteration").build()
        answers, _ = check.solve(altered.query(group="return_contract"), self.solver, 30)
        self.assertEqual(answers, ["sat", "sat"])

    def test_wrong_lazy_relocation_index_is_rejected(self):
        proof = Proof(self.image,"rt_child_wait","iteration")
        address = next(address for address,row in proof.imports.resolved.items()
                       if row["name"] == "waitpid")
        _, offset = self.image.code(".plt",address,16)
        raw = bytearray(self.image.raw)
        pack_into("<I",raw,offset+7,0xffffffff)
        with self.assertRaisesRegex(ValueError,"wrong lazy-binding relocation index"):
            Proof(Image(bytes(raw)),"rt_child_wait","iteration").build()

    def test_inconsistent_assumptions_cannot_pass(self):
        proof = Proof(self.image,"rt_child_release","entry").build()
        proof.assume("false")
        with self.assertRaisesRegex(ValueError,"inconsistent or inconclusive solver verdict"):
            check.solve(proof.query(),self.solver,30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable",type=Path)
    parser.add_argument("--solver",default=os.environ.get("Z3","z3"))
    args = parser.parse_args()
    solver = shutil.which(args.solver)
    if solver is None:
        parser.error("Z3 executable not found")
    NativeMachineRegression.solver = solver
    NativeMachineRegression.image = Image(args.executable.read_bytes())
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(NativeMachineRegression))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
