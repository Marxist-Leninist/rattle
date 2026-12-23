#!/usr/bin/env python3
"""Structural and receipt-integrity controls; optional real compiler receipt."""
import contextlib, io, json, os, pathlib, shutil, tempfile, unittest
import rattle_chain as chain
P=pathlib.Path
HERE=P(__file__).resolve().parent
class ChainTest(unittest.TestCase):
    def test_manifest(self):
        _,rows=chain.manifest(HERE/"chain.example.json")
        self.assertEqual([x[0] for x in rows],["dep","app"])
        with tempfile.TemporaryDirectory() as d:
            p=P(d); shutil.copyfile(HERE/"dep.rt",p/"dep.rt")
            def reject(rows):
                (p/"chain.json").write_text(json.dumps({"schema":chain.SCHEMA,"crates":rows}))
                with self.assertRaises(ValueError):chain.manifest(p/"chain.json")
            a={"name":"dep","source":"dep.rt"}
            for b in (a,{"name":"core","source":"dep.rt"},{"name":"app","source":"../app.rt"},{"name":"app","source":"missing.rt"}):reject([a,b])
    @unittest.skipUnless(os.environ.get("RATTLE_CHAIN_TEST_RECEIPT"),"requires native checked receipt")
    def test_receipt(self):
        original=P(os.environ["RATTLE_CHAIN_TEST_RECEIPT"])
        with contextlib.redirect_stdout(io.StringIO()):chain.verify(original)
        root=P(tempfile.mkdtemp(prefix="rattle-chain-test-"))
        try:
            for i,(rel,mode) in enumerate((("dep.theorem","append"),("dep.theorem","remove"),("dep.contracts.layouts","remove"),("manifest.json","append"),("app/source.rt","append"),("app.typing","append"))):
                dest=root/str(i); shutil.copytree(original,dest)
                f=dest/rel
                if mode=="append":
                    with f.open("ab") as stream:stream.write(b"\0")
                else:f.unlink()
                with self.assertRaises((ValueError,OSError)):chain.verify(dest)
            dest=root/"intact";shutil.copytree(original,dest)
            with contextlib.redirect_stdout(io.StringIO()):chain.verify(dest)
        finally:shutil.rmtree(root)
if __name__=="__main__":unittest.main(verbosity=2)
