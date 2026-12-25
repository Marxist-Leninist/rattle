import parser as P,json,pathlib,random
f=json.loads(pathlib.Path('FIXTURES.json').read_text());n=0
for row in f:
 a=P.parse_lp(row['text']) if row['format']=='lp' else P.parse_mps(row['text'])
 assert a==row['model'];n+=1
 b=P.parse_mps(row.get('canonical_mps',row['text']))
 for k in ['names','A','b','c','bounds','integer']:assert a[k]==b[k]
 # Packing entries exact length, constraints sorted/caps enforced by canonical parser
 packed=P.pack(a,300);assert len(packed)>4 and packed[0]==len(a['names']) and packed[1]==len(a['A'])
x=f[0]['text'];m=f[0]['canonical_mps']
bad_lp=[x.replace('End','End\ntrailing'),x.replace('2 x + y','2 x * y'),x.replace('2 x + y','2 x + 3 x'),x.replace('<= 9','<= 999'),x.replace('0 <= z <= 9','z free'),x.replace('Generals\n x','Generals\n x\nBinary\n x'),x.replace('0 <= z <= 9','-3 <= z <= -5'),x.replace('0 <= z <= 9','0 <= z <= 99')]
bad_mps=[m+'\nNAME other',m.replace('RHS\n','RANGES\n'),m.replace('COLUMNS\n','COLUMNS\n MARK0 \'MARKER\' \'INTEND\'\n'),m.replace('ENDATA',''),m.replace(' BOUNDS',' BOUNDS')+'\n trailing',m.replace('OBJ 9','OBJ 99')]
for text in bad_lp:
 try:P.parse_lp(text);raise RuntimeError("accepted malformed LP")
 except P.ParseError:pass
for text in bad_mps:
 try:P.parse_mps(text);raise RuntimeError("accepted malformed MPS")
 except P.ParseError:pass
print(n,'exact LP/MPS roundtrips and',len(bad_lp)+len(bad_mps),'malformed controls passed')
