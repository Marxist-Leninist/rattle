#!/usr/bin/env python3
# Build my own AnTT-level cases: each is the published SwiGLUSm75.antt with exact single-site edits.
import os,hashlib,json
src=open('pub/gpu/SwiGLUSm75.antt',encoding='utf-8').read()
def rep(s,pairs):
    for old,new,cnt in pairs:
        assert s.count(old)==cnt,(old,s.count(old),cnt); s=s.replace(old,new)
    return s
cases={
 'p0_published':('accept',[]),
 # semantic faults planted in the AnTT word list or in the spec (expected: rejected by the theorem)
 'm_a_body_ex2_to_lg2':('reject',[('(sm75_imm_word 29448 0 0 0, sm75_top_word 261668 2048)','(sm75_imm_word 29448 0 0 0, sm75_top_word 261668 3072)',1)]),
 'm_b_body_rcp_to_rsq':('reject',[('(sm75_imm_word 29448 9 0 0, sm75_top_word 261666 4096)','(sm75_imm_word 29448 9 0 0, sm75_top_word 261666 5120)',1)]),
 'm_c_body_gate_operand_to_x':('reject',[('(sm75_imm_word 29216 8 2 4, sm75_top_word 36808 4194304)','(sm75_imm_word 29216 8 2 2, sm75_top_word 36808 4194304)',1)]),
 'm_d_spec_rcp_to_rsq':('reject',[('(sfu.rcp (F.add binary32 (sfu.ex2 (F.mul binary32 x a)) b))','(sfu.rsq (F.add binary32 (sfu.ex2 (F.mul binary32 x a)) b))',1)]),
 'm_e_body_gate_load_from_x_ptr':('reject',[('(sm75_imm_word 29569 4 4 0, sm75_top_word 3810 2025728)','(sm75_imm_word 29569 4 2 0, sm75_top_word 3810 2025728)',1)]),
 'm_f_body_out_ptr_is_x_buffer':('reject',[('(sm75_const_word 30245 6 6 352, sm75_top_word 262127 126746631)','(sm75_const_word 30245 6 6 360, sm75_top_word 262127 126746631)',1)]),
 'm_g_body_final_fmul_wrong_dest':('reject',[('(sm75_imm_word 29216 9 8 9, sm75_top_word 8144 4194304)','(sm75_imm_word 29216 10 8 9, sm75_top_word 8144 4194304)',1)]),
 # faults in fields the model never decodes (expected: ACCEPTED -> shows what the theorem does not cover)
 'c1_body_all_wait_masks_removed':('accept',[('sm75_top_word 261668 2048','sm75_top_word 3620 2048',1),('sm75_top_word 261666 4096','sm75_top_word 3618 4096',1),
      ('sm75_top_word 262127 126746631','sm75_top_word 4040 126746631',1),('sm75_top_word 262127 4194304','sm75_top_word 4040 4194304',1),('sm75_top_word 262127 65536','sm75_top_word 4040 65536',1),
      ('sm75_top_word 36808 4194304','sm75_top_word 4040 4194304',1),('sm75_top_word 8144 4194304','sm75_top_word 4040 4194304',1)]),
 'c2_all_control_words_zero_incl_store':('accept',None),
 'c3_ftz_and_fmul_flag_bits_cleared':('accept',[('sm75_top_word 262127 65536','sm75_top_word 262127 0',1),('sm75_top_word 262127 4194304','sm75_top_word 262127 0',1),
      ('sm75_top_word 36808 4194304','sm75_top_word 36808 0',1),('sm75_top_word 8144 4194304','sm75_top_word 8144 0',1)]),
}
import re
man={}
for name,(expect,pairs) in cases.items():
    if name=='c2_all_control_words_zero_incl_store':
        body,rest=src.split('abbrev pub swiglu_fp32',1)
        body2,n=re.subn(r'sm75_top_word (\d+) (\d+)\)',lambda m:'sm75_top_word 0 %s)'%m.group(2),body); assert n==12,n
        s=body2+'abbrev pub swiglu_fp32'+rest
        assert s.count("262127")==8,s.count("262127"); s=s.replace('262127','0')   # store control word everywhere it is named
    else: s=rep(src,pairs)
    os.makedirs('proof/'+name,exist_ok=True)
    open('proof/%s/SwiGLUSm75.antt'%name,'w',encoding='utf-8').write(s)
    man[name]=dict(expect=expect,sha256=hashlib.sha256(s.encode()).hexdigest(),changed_lines=sum(1 for a,b in zip(src.split('\n'),s.split('\n')) if a!=b))
json.dump(man,open('proof/cases.json','w'),indent=1)
for k,v in man.items(): print(k,v)
