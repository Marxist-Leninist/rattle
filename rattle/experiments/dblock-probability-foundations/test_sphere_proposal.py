from audit_repair import *
import hashlib
a=generate_frozen_sphere(256,32,.5,12345);assert a['action']=='ISOLATED_NEW_CODEBOOK_CANDIDATE'
b=generate_frozen_sphere(256,32,.5,12345);assert a['raw_sha256']==b['raw_sha256']
assert not a['metrics']['hold']
c=generate_frozen_sphere(256,128,.5,12345);assert c['action']=='ISOLATED_NEW_CODEBOOK_CANDIDATE'
# Impossible all-distinct sufficiently separated 512 points in d2 at this threshold: fail closed.
x=generate_frozen_sphere(512,2,.5,1,attempts=1);assert x['action']=='HOLD_NO_VALID_SPHERE'
s=sigma_audit(.002,80,karras(.002,80,32),4000,'truncated_lognormal')
assert 'PRESERVE_EXISTING_FROZEN_CODEBOOK' in repair_recommendation(a['metrics'],s)
print('SPHERE_PROPOSAL_PASS W32/W128 generated frozen float32 sphere accepted geometry; deterministic hash, impossible crowding hold; existing valid codebook preserved')
print(a['raw_sha256'],c['raw_sha256'])
