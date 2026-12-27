#!/usr/bin/env python3
"""Append six ground-truthed forms without changing any existing signature.

This preparation runs only Python source generation and decoder checks. It does
not compile Rattle, load CUDA or execute a GPU instruction. The full strict
checker build and old/new controls are separate required gates.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys

P=Path(__file__).resolve().parent
UP=P/'upstream'
OUT=P/'candidate_v1'
GEMM=P.parent/'attempt2'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def words(path):
    pattern=r'/\*([0-9a-f]{4,})\*/\s+([^;\n]+);\s*/\* 0x([0-9a-f]{16}) \*/\s*\n\s*/\* 0x([0-9a-f]{16}) \*/'
    return {int(off,16):(text.strip(),int(lo,16),int(hi,16)) for off,text,lo,hi in re.findall(pattern,path.read_text())}


def pred(text):
    neg=text.startswith('!');s=text[1:] if neg else text
    assert s=='PT' or re.fullmatch(r'P[0-6]',s),text
    return (7 if s=='PT' else int(s[1:]))+(8 if neg else 0)


def reg(text):
    text=text.removesuffix('.reuse');assert text=='RZ' or re.fullmatch(r'R[0-9]+',text),text
    return 255 if text=='RZ' else int(text[1:])


def textual_fields(text):
    parts=text.split(None,1);guard=7
    if parts[0].startswith('@'):
        guard=pred(parts[0][1:]);parts=parts[1].split(None,1)
    op,operands=parts;xs=[x.strip() for x in operands.split(',')]
    result={'G':guard}
    def cb(s):
        m=re.fullmatch(r'c\[0x([0-9a-f]+)\]\[0x([0-9a-f]+)\]',s);assert m,s
        bank,offset=map(lambda x:int(x,16),m.groups());assert offset%4==0
        result.update(Cbank=bank,Coff=offset//4)
    if op=='IADD3':
        result.update(zip(('Rd','Ra','Rb','Rc'),map(reg,xs)))
    elif op=='SEL':
        result.update(zip(('Rd','Ra','Rb'),map(reg,xs[:3])));result['Ps']=pred(xs[3])
    elif op=='I2F.U32.RP':result['Rd']=reg(xs[0]);cb(xs[1])
    elif op=='LOP3.LUT':
        result.update(Rd=reg(xs[0]),Ra=reg(xs[1]),Rc=reg(xs[3]),Lut=int(xs[4],16),Ps=pred(xs[5]),Pd=7);cb(xs[2])
    elif op=='ISETP.LT.U32.OR':
        result.update(Pd=pred(xs[0]),Pq=pred(xs[1]),Ra=reg(xs[2]),Ps=pred(xs[4]));cb(xs[3])
    else:raise AssertionError(op)
    return op,result


def replace_once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new,1)


def main():
    if OUT.exists():raise RuntimeError('Preserve prior candidate; fresh generation required')
    old=load(UP/'oracle/oracle.py','old_cubin_oracle')
    assert sha(UP/'spec/SPEC.md')=='612bab5d062cf613ae4ac54e7efa1024807f994656f2655b9d08abd9fdf0bd47'
    assert len(old.FORMS)==118 and len(old.LAYOUTS)==69
    assert (UP/'v1.1/spec/SPEC.md').read_bytes()==(UP/'spec/SPEC.md').read_bytes()
    assert (UP/'v1.1/oracle/oracle.py').read_bytes()==(UP/'oracle/oracle.py').read_bytes()
    layouts=copy.deepcopy(old.LAYOUTS);free=copy.deepcopy(old.FREE)
    layouts[0x207]=[old.G,old.RD,old.RA,old.RB,old.PS]
    free[0x207]=('Rd','Ra','Rb','Ps')
    layouts[0xa12]=[old.G,old.PD,old.RD,old.RA,old.CO,old.CBK,old.RC,('Lut','U',72,8),old.PS]
    free[0xa12]=('Rd','Coff')
    def signature(lo,hi):
        op=lo&0xfff;mask=sum(((1<<w)-1)<<p for n,k,p,w in layouts[op] if n in free[op]);word=lo|(hi<<64)
        fixed=word&~mask&((1<<104)-1)
        return op,fixed&((1<<64)-1),fixed>>64
    specs=json.loads((GEMM/'gemm_specs.json').read_text())
    observations=[];new={};ground=[]
    for record in specs['kernels']:
        name=record['name'];image=GEMM/'out/cubins'/('rattle_gemm_'+name+'.cubin')
        assert sha(image)==record['cubin_sha256']
        source=GEMM/(name+'.sass')
        independent=UP/'v1.1/spec/nvdisasm_gemm'/f'{name}_{record["cubin_sha256"][:12]}.hex.txt'
        w1,w2=words(source),words(independent)
        assert w1==w2 and len(w1)==208
        raw=image.read_bytes();matched=0;new_words=0
        for off,(text,lo,hi) in sorted(w1.items()):
            assert raw[record['text_offset']+off:record['text_offset']+off+16]==lo.to_bytes(8,'little')+hi.to_bytes(8,'little')
            matched+=1
            if old.decode(lo,hi) is not None:continue
            new_words+=1;op=lo&0xfff;assert op in (0x207,0x210,0xa12,0xa0c,0xb06)
            mnemonic,expected=textual_fields(text)
            decoded={n:old.bits(lo,hi,p,w) for n,k,p,w in layouts[op]}
            assert decoded==expected,(name,off,text,decoded,expected)
            sig=signature(lo,hi)
            item=new.setdefault(sig,{'mnemonic':mnemonic,'examples':[],'fields':layouts[op],'free':free[op]})
            assert item['mnemonic']==mnemonic
            item['examples'].append({'image':name,'offset':off,'text':text,'lo':f'{lo:016x}','hi':f'{hi:016x}','decoded_fields':decoded})
        assert new_words==22
        observations.append({'name':name,'cubin_sha256':sha(image),'source_listing_sha256':sha(source),
                             'independent_listing_sha256':sha(independent),'matched_words':matched,'previously_unknown_words':new_words})
    assert len(new)==6
    forms=list(old.FORMS);additions=[]
    for sig,item in sorted(new.items()):
        fid=len(forms);op,lo,hi=sig;name=f'{item["mnemonic"]} [{op:x}] GEMM-v1-{fid}'
        widths={n:1 for n,k,p,w in layouts[op] if k=='R'}
        form=(op,lo,hi,name,widths);forms.append(form)
        additions.append({'id':fid,'op12':f'0x{op:x}','fixed_lo':f'0x{lo:016x}','fixed_hi':f'0x{hi:010x}',
                          'name':name,'widths':widths,'free':list(item['free']),'examples':item['examples']})
    assert len(forms)==124 and forms[:118]==old.FORMS
    # Every pre-existing layout and FREE field remains byte-for-byte equivalent.
    assert all(layouts[k]==v for k,v in old.LAYOUTS.items()) and all(free[k]==v for k,v in old.FREE.items())
    OUT.mkdir();(OUT/'spec').mkdir();(OUT/'oracle').mkdir();(OUT/'rattle/gen').mkdir(parents=True);(OUT/'rattle/src').mkdir();(OUT/'rattle/specs').mkdir()
    spec=(UP/'spec/SPEC.md').read_text()
    newlayouts='| 0x207 | G guard [12,4], Rd GPR [16,8], Ra GPR [24,8], Rb GPR [32,8], Ps pred3+neg [87,4] | Rd, Ra, Rb, Ps |\n| 0xa12 | G guard [12,4], Pd pred3 [81,3], Rd GPR [16,8], Ra GPR [24,8], Coff cbank word offset [40,14], Cbank cbank number [54,5], Rc GPR [64,8], Lut immediate [72,8], Ps pred3+neg [87,4] | Rd, Coff |\n'
    spec=replace_once(spec,'\n### 10.3 Form whitelist','\n'+newlayouts+'\n### 10.3 Form whitelist')
    rows=[]
    for row in additions:
        rows.append(f'| {row["id"]} | {row["op12"]} | {row["fixed_lo"]} | {row["fixed_hi"]} | `{row["name"]}` | - | {len(row["examples"])} | 2 | G | NVIDIA nvdisasm 13.2.86 listing and independent owner listing; exact emitted bytes |')
    spec=replace_once(spec,'\n### 10.4 Register widths','\n'+'\n'.join(rows)+'\n\n### 10.4 Register widths')
    spec='''# Isolated narrow GEMM checker extension v1

This extension preserves upstream forms0..117, all upstream layouts/FREE fields,
and every metadata/range/branch/guard check. Six appended signatures are grounded
in the two pinned GEMM images. For the two new opcodes, only explicitly listed
fields with at least two observed values are FREE. I2F constant offsets remain
fixed separate signatures; no existing FREE mask is widened. The original
corpus paragraphs below describe the original118 forms, followed by this
version's six supplemental rows. Fact n_forms and histogram length become124.
This checker covers structural constraints, not NVIDIA instruction semantics.
The independent listing's Std/Old ELF warning disabled dataflow analysis; only
instruction text and exact128-bit words are used here.

'''+spec
    (OUT/'spec/SPEC.md').write_text(spec)
    oracle=(UP/'oracle/oracle.py').read_text()
    oracle=replace_once(oracle,'LAYOUTS = {','LAYOUTS = {\n    0x207: [G, RD, RA, RB, PS],\n    0xa12: [G, PD, RD, RA, CO, CBK, RC, (\'Lut\', \'U\', 72, 8), PS],')
    oracle=replace_once(oracle,'FREE = {','FREE = {\n    0x207: (\'Rd\', \'Ra\', \'Rb\', \'Ps\'),\n    0xa12: (\'Rd\', \'Coff\'),')
    oracle=replace_once(oracle,']\n# END GENERATED FORMS',''.join('    '+repr(f)+',\n' for f in forms[118:])+']\n# END GENERATED FORMS')
    (OUT/'oracle/oracle.py').write_text(oracle)
    for name in ('build.py','Lib.antt','specs/Lib.antt','gen/gen_invariants.py','driver.c'):
        shutil.copyfile(UP/'rattle'/name,OUT/'rattle'/name)
    gen=(UP/'rattle/gen/gen_tables.py').read_text().replace('len(layouts) == 69','len(layouts) == 71').replace('list(range(118))','list(range(124))').replace('(118 forms)','(124 forms)')
    (OUT/'rattle/gen/gen_tables.py').write_text(gen)
    template=(UP/'rattle/src/cubincheck.rt.in').read_text()
    template=replace_once(template,'form_of(wlo(buf, tof, w), whi(buf, tof, w)) >= 118','form_of(wlo(buf, tof, w), whi(buf, tof, w)) >= 124')
    template=replace_once(template,'if i == 13 {\n        return 118;','if i == 13 {\n        return 124;')
    template=replace_once(template,'i >= 20480 && i < 20598','i >= 20480 && i < 20604')
    template=replace_once(template,'form_of(0, 0) == 118','form_of(0, 0) == 124')
    template=template.replace('n_forms (118)','n_forms (124)').replace('(f < 118)','(f < 124)')
    (OUT/'rattle/src/cubincheck.rt.in').write_text(template)
    driver=(OUT/'rattle/driver.c').read_text();driver=re.sub(r'\b118\b','124',driver);(OUT/'rattle/driver.c').write_text(driver)
    subprocess.run([sys.executable,'-I',str(OUT/'rattle/gen/gen_tables.py'),str(OUT/'spec/SPEC.md'),str(OUT/'rattle/src/cubincheck.rt.in'),str(OUT/'rattle/cubincheck.rt')],check=True)
    subprocess.run([sys.executable,'-I',str(OUT/'rattle/gen/gen_invariants.py'),str(OUT/'rattle/cubincheck.rt'),str(OUT/'rattle/Invariants.antt')],check=True)
    extended=load(OUT/'oracle/oracle.py','gemm_extended_oracle')
    rows=[]
    for record in specs['kernels']:
        image=GEMM/'out/cubins'/('rattle_gemm_'+record['name']+'.cubin');code,detail,_=extended.check(image.read_bytes())
        rows.append({'name':record['name'],'image_sha256':sha(image),'python_oracle_code':code,'detail':detail})
        assert code==0,(record['name'],code,detail)
    manifest={str(p.relative_to(OUT)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    receipt={'schema':'narrow-gemm-checker-preparation-v1','passed':True,'original_forms_preserved':118,'new_form_count':6,'total_forms':124,
             'original_free_masks_unchanged':True,'source_snapshot_sha256':'bb28aff11c60062afa7b13273db5dda6e0482e0e1ccc8a0e8924e56373cf104d',
             'ground_truth':observations,'additional_forms':additions,'oracle_images':rows,'source_files':manifest,
             'rattle_compile_performed':False,'gpu_contexts_created':0,'gpu_launches':0,
             'scope':'Source generation and exact word/field transcription checks only; strict Rattle build and corpus/negative controls remain required.'}
    (P/'preparation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'prepared':True,'forms':len(forms),'new_forms':len(additions),'oracle_codes':[r['python_oracle_code'] for r in rows],'source_files':len(manifest)}))


if __name__=='__main__':main()
