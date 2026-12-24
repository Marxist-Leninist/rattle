#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
import json
import random
import unittest

from repeat_fixtures import A, B, all_cases, join, tok_blocks
from repeat_oracle import BOUNDARY, MAX_BLOCKS, MAX_BLOCK_TOKENS, MAX_CHARS, MAX_CHUNKS, evaluate


class OracleTests(unittest.TestCase):
    def test_labeled_fixture_matrix(self):
        for c in all_cases():
            with self.subTest(name=c["name"]):
                got = evaluate(c["kind"], c["chunks"], c["protections"])
                actual = [(e["period"],e["kind"],e["cross_continue"]) for e in got["events"]]
                self.assertEqual(actual,c["expected"])
                self.assertEqual(got["preservation_mismatches"],c["mismatch"])

    def test_continue_completion_and_no_per_chunk_false_confirmation(self):
        c = next(c for c in all_cases() if c["name"] == "loop_cross_90s_continue")
        parts = c["chunks"]
        self.assertFalse(evaluate(c["kind"],parts[:1],final=False)["events"])
        self.assertTrue(evaluate(c["kind"],parts,final=False)["events"])
        for part in parts:
            self.assertFalse(evaluate(c["kind"],[part])["events"])
        self.assertEqual(evaluate(c["kind"],parts)["events"][0]["detected_chunk"],1)
        # A final paragraph is NOT evidence until answer completion or its delimiter.
        text = join([A,B]*3)
        self.assertFalse(evaluate("paragraph",[text],final=False)["events"])
        self.assertTrue(evaluate("paragraph",[text],final=True)["events"])

    def test_every_two_chunk_split(self):
        # Including mid-word, mid-delimiter, and the exact Continue boundary.
        raw = join([A,B]*3)
        n = 0
        for k in range(1,len(raw)):
            got = evaluate("paragraph",[raw[:k],raw[k:]])["events"]
            self.assertEqual([(e["start"],e["period"],e["end_exclusive"]) for e in got],[(0,2,6)])
            n+=1
        self.assertGreater(n,1000)

    def test_generated_period_oracle(self):
        rng = random.Random(20261224)
        for k in range(150):
            with self.subTest(trial=k):
                period = [2,3][k%2]
                blocks = [list(range(1000*j + 100,1000*j+140)) for j in range(period)]
                rng.shuffle(blocks)
                raw = tok_blocks(blocks*3)
                cuts=sorted(rng.sample(range(1,len(raw)),3))
                positions=[0]+cuts+[len(raw)]
                parts=[raw[a:b] for a,b in zip(positions,positions[1:])]
                got=evaluate("tokens",parts)
                self.assertEqual([(e["period"],e["kind"]) for e in got["events"]],[(period,"exact_normalized")])
                self.assertFalse(evaluate("tokens",[tok_blocks(blocks*2)])["events"])

    def test_protected_ranges_not_self_declared_and_literal_checks(self):
        c = next(c for c in all_cases() if c["name"] == "deliberate_refrain_literal")
        self.assertFalse(evaluate(c["kind"],c["chunks"],c["protections"])["events"])
        self.assertTrue(evaluate(c["kind"],c["chunks"])["events"])
        wrong = [{"start":0,"literal":[A.replace("oaks","OAKS"),B]*3}]
        got = evaluate(c["kind"],c["chunks"],wrong)
        self.assertEqual(got["preservation_mismatches"],[0,2,4])
        self.assertTrue(got["events"])
        # Empty answer instead of a demanded quote does not pass preservation.
        self.assertEqual(evaluate(c["kind"],[],c["protections"])["preservation_mismatches"],list(range(6)))

    def test_explicit_resource_bounds(self):
        invalid = [
            ("paragraph",["x"]*(MAX_CHUNKS+1)),
            ("paragraph",["x"*(MAX_CHARS+1)]),
            ("paragraph",["word "* (MAX_BLOCK_TOKENS+1)]),
            ("paragraph",["\n\n".join(f"block {i}" for i in range(MAX_BLOCKS+1))]),
            ("tokens",[[0,BOUNDARY,-2]]),
            ("tokens",[[True]]),
            ("tokens",[[2**32]]),
            ("tokens",[[0]*(MAX_BLOCK_TOKENS+1)]),
        ]
        for kind, chunks in invalid:
            with self.subTest(kind=kind, size=len(chunks)):
                with self.assertRaises(ValueError):
                    evaluate(kind,chunks)

    def test_text_and_token_blocks_with_empty_chunks(self):
        self.assertFalse(evaluate("paragraph",["","","\n\n "] )["events"])
        self.assertEqual(evaluate("tokens",[[],[-1],[]])["blocks"],0)
        normalized=join([A,B]*3).replace("\n","\r\n")
        cut=normalized.index("\r\n")+1
        self.assertEqual(evaluate("paragraph",[normalized[:cut],normalized[cut:]])["events"][0]["period"],2)


if __name__ == "__main__":
    if __import__("sys").argv[1:] == ["--json-fixtures"]:
        print(json.dumps(all_cases(),ensure_ascii=False,indent=2))
    else:
        unittest.main(verbosity=2)
