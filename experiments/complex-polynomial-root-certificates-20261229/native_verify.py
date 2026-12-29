"""An exact host certificate check using the proved Rattle ray-code CLI.

The finite native table is generated from the actual ELF, hash-pinned, exhaustively
compared with the independent sign rule, then reused by the host verifier. The exact
rational determinants and interval enclosures are still computed by Python, not Rattle.
"""
from pathlib import Path
import hashlib,itertools,json,subprocess,sys
from complex_roots import verify,decode,expected_ray_table

class CountingTable(dict):
    def __init__(self,values):
        super().__init__(values);self.lookups=0
    def __getitem__(self,key):
        self.lookups+=1;return super().__getitem__(key)
def load_native_table(binary,wanted):
    p=Path(binary).resolve()
    if hashlib.sha256(p.read_bytes()).hexdigest()!=wanted:raise ValueError("native executable hash mismatch")
    def run(args):
        r=subprocess.run([str(p),*args],env={"PATH":"/usr/bin:/bin"},stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=4)
        if r.stdout or r.stderr:raise ValueError("unexpected native output")
        return r.returncode
    values={t:run([str(x) for x in t]) for t in itertools.product(range(3),repeat=3)}
    if values!=expected_ray_table():raise ValueError("native ray-code parity mismatch")
    invalid=[[],["0"],["0","1"],["0","1","2","0"],["3","1","2"],["-1","1","2"],["00","1","2"],["x","1","2"]]
    if any(run(args)!=4 for args in invalid):raise ValueError("native input admission mismatch")
    return CountingTable(values)
def verify_native(coefficients,certificate,binary,wanted):
    t=load_native_table(binary,wanted)
    ok=verify(coefficients,certificate,ray_table=t)
    return {"verified":ok,"native_cli_cases":27,"invalid_cli_cases":8,"native_table_lookups":t.lookups}
if __name__=="__main__":
    if len(sys.argv)!=4:raise SystemExit("usage: python native_verify.py certificate.json proved-executable expected-sha256")
    with open(sys.argv[1]) as f:obj=json.load(f)
    result=verify_native(obj["coefficients"],decode(obj["certificate"]),sys.argv[2],sys.argv[3]);print(json.dumps(result))
    if not result["verified"]:raise SystemExit(1)

