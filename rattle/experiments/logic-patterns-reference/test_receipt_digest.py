# Independent Python/JavaScript reference parity (not native Rattle).
import hashlib,struct,subprocess
h=hashlib.sha256()
for p in range(256):
    for c in range(256):
        bad=p&(~c&255)
        r=bad if bad else 512 if p==0 else 256
        h.update(struct.pack("<H",r))
expected=h.hexdigest()
js='import {receipt} from "./logic-patterns.mjs";import {createHash} from "node:crypto";let h=createHash("sha256"),b=Buffer.alloc(2);for(let p=0;p<256;p++)for(let c=0;c<256;c++){b.writeUInt16LE(receipt(p,c));h.update(b)}console.log(h.digest("hex"));'
actual=subprocess.check_output(["node","--input-type=module","-e",js],text=True).strip()
assert actual==expected=="d56646f2fa08414494e5af8b3eff00d0522d5eab500e8bc1b795fc9e7cdfa439"
print("REFERENCE_DIGEST_PASS",expected)
