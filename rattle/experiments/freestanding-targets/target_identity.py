#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Identity binding for multi-target verification artifacts; NOT a proof checker.

A portable source theorem may be reusable when truly quantified over ThisTarget.
A linked target verdict must additionally bind target-specific inputs and bytes.
This helper only calculates/checks cache identities, not whether any theorem holds.
"""
import hashlib
import json
import re
import unittest

FIELDS={"source_contract_sha256","compiler_sha256","backend_sha256",
        "machine_model_sha256","environment_model_sha256","abi_sha256",
        "dependency_contracts_sha256","artifact_sha256"}
TARGETS={"x86_64-linux", "x86_64-bare-none", "aarch64-linux", "aarch64-bare-none"}
HEX=re.compile(r"^[0-9a-f]{64}$")

def verdict_identity(binding):
    if set(binding) != FIELDS | {"target"}:
        raise ValueError("unexpected/missing binding fields")
    if binding["target"] not in TARGETS:
        raise ValueError("unknown target")
    if not all(isinstance(binding[k],str) and HEX.fullmatch(binding[k]) for k in FIELDS):
        raise ValueError("each digest must be canonical SHA256")
    raw=json.dumps(binding,sort_keys=True,separators=(",",":")).encode("ascii")
    return hashlib.sha256(b"rattle-target-verdict-identity-v1\0"+raw).hexdigest()

def receipt_matches(binding, claimed_identity):
    return verdict_identity(binding)==claimed_identity

class TestIdentity(unittest.TestCase):
    def setUp(self):
        self.b={k:hashlib.sha256(k.encode()).hexdigest() for k in FIELDS}
        self.b["target"]="x86_64-linux"
        self.key=verdict_identity(self.b)
    def test_order(self):
        self.assertEqual(self.key,verdict_identity(dict(reversed(list(self.b.items())))))
    def test_all_fields_bind(self):
        for field in FIELDS:
            with self.subTest(field=field):
                changed={**self.b,field:"a"*64}
                self.assertFalse(receipt_matches(changed,self.key))
    def test_distinct_targets(self):
        for target in TARGETS - {"x86_64-linux"}:
            self.assertFalse(receipt_matches({**self.b,"target":target},self.key))
    def test_missing_extra_invalid(self):
        for field in FIELDS:
            incomplete={k:v for k,v in self.b.items() if k!=field}
            with self.assertRaises(ValueError): verdict_identity(incomplete)
        with self.assertRaises(ValueError): verdict_identity({**self.b,"verified":True})
        with self.assertRaises(ValueError): verdict_identity({**self.b,"abi_sha256":"bad"})
        with self.assertRaises(ValueError): verdict_identity({**self.b,"target":"anything"})

if __name__=="__main__":
    unittest.main()
