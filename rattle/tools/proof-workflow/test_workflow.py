#!/usr/bin/env python3
"""Require a trusted actual local compiler profile for integration tests."""
import hashlib,json,os,pathlib,subprocess,sys,tempfile,unittest
import rattle_proof as rp
P=pathlib.Path
BASE=P(__file__).resolve().parent
RAW=(BASE/"example.rt").read_bytes()
PROFILE=os.environ.get("RATTLE_PROOF_TEST_PROFILE")
class Framing(unittest.TestCase):
    def test_extract(self):
        code,proof=rp.parse(RAW);self.assertIn(b"fn next_end",code);self.assertIn(b"default_tactic",proof)
        self.assertNotIn(b"default_tactic",code);self.assertEqual(code.count(b"\n"),RAW.count(b"\n"))
    def test_invalid_frames(self):
        cases=[b"",b"fn main() {}\n",b"//%rattle proof Lib.antt\n//| x\n",b"//%rattle end\n",
               RAW+RAW,RAW+b"fn extra() {}\n",RAW.replace(b"//| from",b"from",1),RAW.replace(b"Lib.antt\n",b"../Lib.antt\n",1),
               b"\xff",RAW+b"\x00",RAW.replace(b"//| from",b"//%rattle proof Lib.antt\n//| from",1)]
        for c in cases:
            with self.subTest(c=c[:40]),self.assertRaises((ValueError,UnicodeError)):rp.parse(c)
@unittest.skipUnless(PROFILE,"set RATTLE_PROOF_TEST_PROFILE to actually run proof compiler")
class RealCompiler(unittest.TestCase):
    def run_case(self,root,name,src,profile=None):
        s=root/(name+".rt");s.write_bytes(src);out=root/name
        r=subprocess.run([sys.executable,"-B",str(BASE/"rattle_proof.py"),"check",str(s),"--profile",str(profile or P(PROFILE).resolve()),"--crate","nonneural_prefix","--out",str(out)],capture_output=True,text=True,timeout=145)
        return r,out
    def test_real_valid_false_invalid_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            q=P(d)
            good,out=self.run_case(q,"good",RAW)
            self.assertEqual(good.returncode,0,good.stderr)
            receipt=json.loads((out/"CHECKED.json").read_text());self.assertFalse(receipt["executable_verified"])
            self.assertEqual([x["step"] for x in receipt["stages"]],["theorem","typing"])
            self.assertEqual(rp.verify_receipt(out),0)
            bad,p=self.run_case(q,"bad_math",RAW.replace(b"end * 64\n}",b"end * 64 + 1\n}",1))
            self.assertNotEqual(bad.returncode,0);self.assertFalse((p/"CHECKED.json").exists())
            self.assertEqual(json.loads((p/"FAILED.json").read_text())["status"],"failed")
            wrong,p=self.run_case(q,"bad_proof",RAW.replace(b"use auto as default_tactic",b"use not_existing as default_tactic"))
            self.assertNotEqual(wrong.returncode,0);self.assertFalse((p/"CHECKED.json").exists())
            tampered=json.loads(P(PROFILE).read_text());tampered["pins"]["compiler"]="0"*64;tp=q/"bad-profile.json";tp.write_text(json.dumps(tampered))
            refused,p=self.run_case(q,"pin_mismatch",RAW,tp)
            self.assertEqual(refused.returncode,2);self.assertFalse(p.exists())
            collision,p=self.run_case(q,"good",RAW);self.assertEqual(collision.returncode,2)
            self.assertEqual(rp.verify_receipt(out),0)
            with open(out/"program.typing","ab") as f:f.write(b"tamper")
            with self.assertRaises(ValueError):rp.verify_receipt(out)
if __name__=="__main__":unittest.main(verbosity=2)
