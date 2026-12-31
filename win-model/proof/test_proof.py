# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Negative controls for the proof checker. Mutations exist only in memory."""

import os
from pathlib import Path
import tempfile
import unittest

import z3 as z

from abi import adapters, prove_adapter
from bounded import reciprocal
from entries import RELEASE
from machine import Image, State, require, Refused, theorem
from scalar import Parser, Semantics, prove_scalar
from verify import input_map, strict, WORKER


class Rules(unittest.TestCase):
    def test_checked_scalar_source_matches_worker(self):
        core = WORKER.read_text(encoding="utf-8").split("#[unconfined]", 1)[0].rstrip()
        self.assertEqual(core, (WORKER.parents[1] / "contracts.rt").read_text(encoding="utf-8").rstrip())
        self.assertIn("lo ≤ result", core)
        self.assertEqual(len(Parser(core).parse()), 10)

    def test_refuses_empty_domain(self):
        x = z.BitVec("x", 64)
        with self.assertRaisesRegex(Refused, "empty"):
            theorem("none", z.And(x == 1, x == 2), [x == 3])

    def test_rejects_inexact_reciprocal(self):
        with self.assertRaisesRegex(Refused, "inexact"):
            reciprocal(0xCCCCCCCCCCCCCCCC, 3, (1 << 64) - 1)

    def test_windows_checkout_without_symlink_permissions(self):
        from verify import model_bytes

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / "antt/lib/src/Bool.antt"
            a.parent.mkdir(parents=True)
            b = root / "antt/third_party/lean4/lib/src/Bool.antt"
            b.parent.mkdir(parents=True)
            b.write_bytes(b"-- a module")
            a.write_bytes(b"../../third_party/lean4/lib/src/Bool.antt")
            self.assertEqual(model_bytes(a, root), b.read_bytes())
            for invalid in (
                b"../../third_party/lean4/lib/src/Another.antt",
                b"../../../outside",
                b"../../third_party/lean4/lib/../unexpected",
            ):
                a.write_bytes(invalid)
                with self.assertRaises(Refused):
                    model_bytes(a, root)

    def test_x86_placeholder_missing_target(self):
        from verify import model_bytes

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / "x86-model/x86/antt/X86/Init.antt"
            a.parent.mkdir(parents=True)
            a.write_bytes(b"../../../third_party/lean4/x86/antt/X86/Init.antt")
            with self.assertRaisesRegex(Refused, "missing third-party"):
                model_bytes(a, root)

    def test_parser_rejects_unsupported_syntax(self):
        accepted = "#[total] pub fn f(x: u64) -> u64 ensures { result ≡ x } { x }"
        for bad in (
            "",
            accepted + accepted,
            accepted.replace("total", "unconfined"),
            accepted.replace("u64", "i64"),
            accepted.replace(" { x }", " { f(x) }"),
            accepted + " const A: u64 = 9;",
            accepted.replace("x }", "x } /* comment */", 1),
        ):
            with self.subTest(code=bad), self.assertRaises(Refused):
                Parser(bad).parse()

    def test_dead_branch_does_not_add_an_assumption(self):
        code = "#[total] pub fn f(x: u64) -> u64 ensures { result ≡ 0 } { if x == 0 { 0 } else { 0 / x } }"
        for broken in (False, True):
            defs = Parser(code.replace("x == 0", "x != 0") if broken else code).parse()
            s = Semantics(defs)
            s.call("f", [z.BitVec("x", 64)], z.BoolVal(True), root=True)
            if broken:
                with self.assertRaisesRegex(Refused, "counterexample"):
                    theorem("bad", s.domain, s.checks)
            else:
                theorem("good", s.domain, s.checks)

    def test_source_overflow_rejected_even_when_wrapping_would_meet_post(self):
        defs = Parser(
            "#[total] pub fn f(x: u64) -> u64 ensures { result ≤ 18446744073709551615 } { x + 1 }"
        ).parse()
        s = Semantics(defs)
        s.call("f", [z.BitVec("x", 64)], z.BoolVal(True), root=True)
        with self.assertRaisesRegex(Refused, "counterexample"):
            theorem("overflow", s.domain, s.checks)

    def test_not_an_image(self):
        with self.assertRaises(Refused):
            Image(b"")
        with self.assertRaises(Refused):
            strict([("entry", 4), ("entry", 6)])

    def test_beyond_stack_and_undefined_flags(self):
        s = State("frame", frame=(-16, 16))
        s.strict_stack = True
        for offset in (-8, 16, 3):
            with self.assertRaises(Refused):
                s.load(s.stack + offset)
        with self.assertRaises(Refused):
            s.condition("e")

    def test_function_pointer_is_not_source(self):
        with self.assertRaises(Refused):
            Parser("#[total] pub fn f(x: u64) -> u64 ensures { result ≡ x } { callback(x) }").parse()


@unittest.skipUnless(os.environ.get("CAPTION_PE"), "set CAPTION_PE to the reviewed Windows image")
class ByteChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = Path(os.environ["CAPTION_PE"]).read_bytes()
        cls.image = Image(cls.original)
        require(cls.image.sha256 == RELEASE, "negative controls require the reviewed Windows caption image")
        _, cls.defs, rows, _ = input_map(cls.image, None, None)
        cls.rows = {r["name"]: r for r in rows}

    def changed(self, pc, at, value):
        ins = self.image.instruction(pc)
        offset = self.image.code[2] + pc - self.image.code[0]
        i = offset + (ins.len + at if at < 0 else at)
        self.assertTrue(offset <= i < offset + ins.len)
        b = bytearray(self.original)
        self.assertNotEqual(b[i], value)
        b[i] = value
        return Image(bytes(b))

    def test_rejects_one_semantic_error_per_function(self):
        cases = {
            "clamp_u64": (0x7AB3, 2, 0x42),
            "fir21_kaiser_decimate_u16": (0x94CF, -4, 0xBD),
            "fir21_dc_identity": (0x9F6F, -4, 0x7D),
            "vad_update_noise_floor": (0x9882, -4, 0x93),
            "vad_onset_thresh": (0xA01F, -1, 0x15),
            "vad_sustain_thresh": (0xA08E, -1, 0x06),
            "vad_classify_frame": (0x9807, 1, 0x92),
            "segment_action": (0x98E3, -4, 0x03),
            "lang_hysteresis_step": (0x7AF7, -1, 0x59),
            "caption_guard_verdict": (0x7B31, 1, 0x82),
        }
        self.assertEqual(set(cases), set(self.rows))
        for name, change in cases.items():
            with self.subTest(function=name):
                other = self.changed(*change)
                # Deliberately exercise the semantics independently of the
                # preliminary hash test. Each mutant must yield a real witness.
                if name == "fir21_kaiser_decimate_u16":
                    # Explicit witness: only the centre tap is nonzero. A unit
                    # error in that coefficient changes the PCM sample by one.
                    # The full positive proof still covers every input.
                    self.assertEqual(self.centre_tap(self.image), 8892)
                    self.assertEqual(self.centre_tap(other), 8893)
                else:
                    with self.assertRaisesRegex(Refused, "counterexample"):
                        prove_scalar(other, self.defs, self.rows[name])

    def centre_tap(self, image):
        from entries import Limits, PARAMS, manifest
        from machine import paths, word

        fn = next(f for f in manifest() if f.name == "fir21_kaiser_decimate_u16")
        limits = Limits(image, fn)
        state = State("centre_tap", frame=(-120, 128))
        state.strict_stack = True
        for k in range(21):
            sample = word(32768 if k == 10 else 0)
            if k < len(PARAMS):
                state.r[PARAMS[k]] = sample
            else:
                state.mem[(k - 5) * 8] = sample
        returns = []
        for end, out in paths(image, fn.entry, state, limits):
            live = z.simplify(out.pc)
            if z.is_false(live):
                continue
            self.assertTrue(z.is_true(live))
            self.assertIn(end, limits.returns)
            returns.append(z.simplify(out.r["rax"]).as_long())
        self.assertEqual(len(returns), 1)
        return returns[0]

    def test_moved_fifth_argument(self):
        for api, start in adapters(self.image).items():
            with self.subTest(api=api):
                other = self.changed(start + 0x6C, -1, 0x18)
                with self.assertRaisesRegex(Refused, "counterexample"):
                    prove_adapter(other, api, start, 8)

    def test_stack_guard_and_handle(self):
        start = adapters(self.image)["ReadFile"]
        for change in ((start + 0x4C, 1, 0x8D), (start + 0x55, -1, 0xD8)):
            with self.subTest(mutation=change):
                other = self.changed(*change)
                with self.assertRaisesRegex(Refused, "counterexample"):
                    prove_adapter(other, "ReadFile", start, 8)

    def test_wrong_return_or_truncated_function(self):
        original = self.rows["clamp_u64"]
        altered = self.changed(0x7AC1, 0, 0x90)
        with self.assertRaises(Refused):
            prove_scalar(altered, self.defs, original)
        with self.assertRaises(Refused):
            prove_scalar(self.image, self.defs, {**original, "end": 0x7AC1})

    def test_false_contract_and_stale_image(self):
        altered = (
            WORKER.read_text(encoding="utf-8")
            .split("#[unconfined]", 1)[0]
            .replace("(lo ≤ result)", "(result < lo)", 1)
        )
        with self.assertRaisesRegex(Refused, "counterexample"):
            prove_scalar(self.image, Parser(altered).parse(), self.rows["clamp_u64"])
        with self.assertRaisesRegex(Refused, "unknown build"):
            input_map(self.changed(0x7AC1, 0, 0x90), None, None)

    def test_empty_wrong_or_partial_map(self):
        from machine import sha
        import json

        code = b"#[total] pub fn f(x: u64) -> u64 ensures { result == x } { x }"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "contracts.rt"
            src.write_bytes(code)
            layout = Path(tmp) / "layout.json"
            for rows in ([], [{"name": "wrong"}]):
                layout.write_text(
                    json.dumps(
                        dict(
                            target="x86_64-windows",
                            image_sha256=self.image.sha256,
                            source_sha256=sha(code),
                            file_io=False,
                            functions=rows,
                        )
                    )
                )
                with self.assertRaises(Refused):
                    input_map(self.image, src, layout)

    def test_rejects_writable_text(self):
        import pefile

        p = pefile.PE(data=self.original, fast_load=True)
        text = next(s for s in p.sections if s.Name.startswith(b".text"))
        data = bytearray(self.original)
        data[text.get_file_offset() + 39] |= 0x80
        with self.assertRaisesRegex(Refused, "section policy"):
            Image(bytes(data))


if __name__ == "__main__":
    unittest.main()
