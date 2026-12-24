import c_model as c, c_model_original as old
import json
from pycparser.c_parser import ParseError
src=c.source
assert c.lower(src)==c.expand_numpy()==old.lower(src)
bad=[
('scalar-double',src.replace('float lr','double lr')),
('return-signed',src.replace('uint64_t adamw_c','int adamw_c')),
('pointer-double',src.replace('float *restrict p','double *restrict p')),
('gradient-mutable',src.replace('const float *restrict g','float *restrict g')),
('n-signed',src.replace('uint64_t n','int n')),
('i-narrow',src.replace('uint64_t i','unsigned char i')),
('volatile-local',src.replace('const float w','volatile float w')),
('macro',src.replace('#include <math.h>','#include <math.h>\n#define sqrtf(x) (x)')),
('unknown-include',src.replace('#include <math.h>','#include <other.h>')),
('pointer-volatile',src.replace('float *restrict p','volatile float *restrict p')),
('alias',src.replace('restrict','')),
('bad-index',src.replace('g[i]','g[i+1]')),
('bad-bound',src.replace('i<n','i<=n')),
('bad-libcall',src.replace('sqrtf(vv/c2)','sinf(vv/c2)')),
]
rows=[]
for name,s in bad:
 try:old.lower(s); prior=True
 except (ValueError,ParseError,AttributeError):prior=False
 try:c.lower(s); post=True
 except (ValueError,ParseError,AttributeError):post=False
 assert not post,name
 rows.append(dict(case=name,previous_admitted=prior,new_rejected=True))
print(json.dumps(dict(exact_ordered_tree=True,negative_controls=len(rows),previous_admitted=sum(x['previous_admitted'] for x in rows),rows=rows,scope='restricted source-class admission only; no arbitrary C, optimizer or native theorem claim'),indent=2))
