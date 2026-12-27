# SPDX-License-Identifier: Apache-2.0
"""Generate reproducible small-row sm_75 SASS tables. ptxas is build-only."""
from pathlib import Path
import os, json, subprocess, struct, hashlib, io
ROOT = Path(__file__).resolve().parent
V1 = Path(os.getenv('V1', ROOT.parent / 'rattle-gpu-fp32-softmax-20261226'))
MODES = {'forward': ('x','p'), 'backward': ('p','g','dx'), 'joint': ('x','g','p','dx')}


def kernel(mode, fixed):
    # One warp owns one complete row, with two registers per lane in the general case.
    name = 'rattle_' + mode + ('_32' if fixed else '_small')
    params = ['.param .u64 a_' + x for x in MODES[mode]] + ['.param .u32 B']
    if not fixed:
        params += ['.param .u32 N']
        if mode != 'backward':
            params += ['.param .u32 causal']
    code = [
        '.version 8.0', '.target sm_75', '.address_size 64',
        '.visible .entry ' + name + '(\n    ' + ',\n    '.join(params) + '\n)',
        '.reqntid 256,1,1', '{',
        '.reg .u32 tid,bid,warp,row,rows,lane,n,idx,c,eff,h,q;',
        '.reg .u64 off,base,addr;',
        '.reg .pred quit,full,v<2>,t<2>,empty;',
        '.reg .f32 x<2>,p<2>,g<2>,dx<2>,m,tmp,s,r;',
        'mov.u32 tid, %tid.x;', 'mov.u32 bid, %ctaid.x;',
        'shr.u32 warp, tid, 5;', 'mad.lo.u32 row, bid, 8, warp;',
        'ld.param.u32 rows, [B];','setp.ge.u32 quit,row,rows;', '@quit ret;',
        'and.b32 lane,tid,31;', 'mov.u32 n,32;' if fixed else 'ld.param.u32 n,[N];',
        'mad.lo.u32 idx,row,n,lane;','mul.wide.u32 off,idx,4;']
    slots = range(1 if fixed else 2)
    if not fixed:
        code += ['add.u32 h,lane,32;','setp.lt.u32 v0,lane,n;','setp.lt.u32 v1,h,n;']
        if mode != 'backward':
            code += ['ld.param.u32 c,[causal];','setp.eq.u32 full,c,0;',
                     'max.u32 c,c,1;', 'rem.u32 q,row,c;','add.u32 eff,q,1;',
                     'min.u32 eff,n,eff;','selp.u32 eff,n,eff,full;',
                     'setp.lt.u32 t0,lane,eff;','setp.lt.u32 t1,h,eff;']
    def mem(x, write=False):
        code.extend([f'ld.param.u64 base,[a_{x}];','add.u64 addr,base,off;'])
        for j in slots:
            pred = '' if fixed else ('@t' if x == 'x' else '@v') + str(j) + ' '
            if not fixed and not write:
                code.append(f'mov.f32 {x}{j},' + ('0fFF800000;' if x == 'x' else '0f00000000;'))
            ptr = '[addr]' if j==0 else '[addr+128]'
            code.append(pred + (f'st.global.f32 {ptr},{x}{j};' if write else f'ld.global.f32 {x}{j},{ptr};'))
    def butterfly(dst,op):
        for k in (16,8,4,2,1):
            code.extend([f'shfl.sync.bfly.b32 tmp,{dst},{k},31,0xffffffff;',
                         f'{op}.f32 {dst},{dst},tmp;'])
    if mode != 'backward':
        mem('x')
    else:
        mem('p')
    if mode != 'forward':
        mem('g')
    if mode != 'backward':
        code.append('mov.f32 m,x0;' if fixed else 'max.f32 m,x0,x1;')
        butterfly('m','max')
        # A fully masked row uses max=0 and denominator=1. No 0/0 or -inf - -inf.
        code.extend(['setp.eq.f32 empty,m,0fFF800000;', 'selp.f32 m,0f00000000,m,empty;'])
        for j in slots:
            code.extend([f'sub.rn.f32 tmp,x{j},m;', 'mul.rn.f32 tmp,tmp,0f3fb8aa3b;',
                         f'ex2.approx.ftz.f32 p{j},tmp;'])
        code.append('mov.f32 s,p0;' if fixed else 'add.rn.f32 s,p0,p1;')
        butterfly('s','add.rn')
        code.extend(['selp.f32 s,0f3f800000,s,empty;', 'rcp.approx.ftz.f32 r,s;'])
        for j in slots:
            code.append(f'mul.rn.f32 p{j},p{j},r;')
        mem('p',True)
    if mode != 'forward':
        code.append('mul.rn.f32 s,g0,p0;')
        if not fixed:
            code.append('fma.rn.f32 s,g1,p1,s;')
        butterfly('s','add.rn')
        for j in slots:
            code.extend([f'sub.rn.f32 tmp,g{j},s;', f'mul.rn.f32 dx{j},p{j},tmp;'])
        mem('dx',True)
    return name, '\n'.join(code + ['ret;','}', '']), [8]*len(MODES[mode])+[4]*(len(params)-len(MODES[mode]))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def generate():
    from elftools.elf.elffile import ELFFile
    build = ROOT/'build'
    build.mkdir(exist_ok=True)
    profiles = {}
    src = (V1/'rattle_gpu_fp32_softmax.rt').read_text()
    helper = src[src.index('#[total]\nfn write_slot_le'):].split('#[unsafe(no_mangle)]')[0]
    tables, branches, specs, inv = [],[],[],[]
    for fixed in (True, False):
        for mode in MODES:
            name, ptx, sizes = kernel(mode, fixed)
            pt, cub = build/(name+'.ptx'), build/(name+'.cubin')
            pt.write_text(ptx)
            subprocess.run([os.getenv('PTXAS','ptxas'),'-arch=sm_75','-O3','-v',str(pt),'-o',str(cub)], check=True)
            buf = cub.read_bytes()
            elf = ELFFile(io.BytesIO(buf))
            section = elf.get_section_by_name('.text.'+name)
            start, length = section['sh_offset'], section['sh_size']
            raw = section.data()
            blank = buf[:start] + bytes(length) + buf[start+length:]
            if not (length % 16 == 0 and length <= 6400 and section['sh_flags'] & 4):
                raise ValueError(name)
            words = list(struct.iter_unpack('<QQ',raw))
            i,k = len(profiles),len(words)
            profiles[name] = dict(kind=i, arg_sizes=sizes, offset=start, length=length,
                text_sha=sha(raw), cubin_sha=sha(buf), zero_sha=sha(blank),
                prefix=buf[:start].hex(), suffix=buf[start+length:].hex(),
                registers=section['sh_info'] >> 24)
            for suffix, data, ty in [('L',[a for a,b in words],'u64'),
                                     ('H',[b & ((1<<41)-1) for a,b in words],'u64'),
                                     ('C',[b>>41 for a,b in words],'u32')]:
                tables.append(f'const K{i}{suffix}: [{ty}; {k}] = [\n' +
                    '\n'.join('    '+', '.join(hex(x) for x in data[j:j+4])+',' for j in range(0,k,4))+'\n];')
            specs.append(f'(kind ≡ pos {i} → result ≡ {length})')
            branches.append(f"""    if kind == {i} {{
        let mut i: usize = 0;
        'emit{i}: while i < {k} {{
            write_slot_le(out_buf, i, K{i}L[i], K{i}H[i], K{i}C[i]);
            i = i + 1;
        }}
        return {length};
    }}""")
            inv += [f'    emit{i} = λ _. ⊤;', f'    emit{i}-measure = λ it. {k} - it.i;']
    header = '''// SPDX-License-Identifier: Apache-2.0
//! Generated by make_kernels.py. The proof contract establishes length and safe writes.
//! The independent byte check binds each full output to the assembled reference.
#![dialect(Rattle)]
#![targets("x86_64-linux")]
'''
    app = '''
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_emit_small(kind: i64, out_buf: &mut [u8; 6400]) -> u64
    ensures exact_emitted_len {
        ''' + '\n        × '.join(specs) + '''
    }
{
''' + '\n'.join(branches) + '''
    0
}

#[total]
pub fn main() {}
'''
    (ROOT/'small.rt').write_text(header+'\n\n'.join(tables)+'\n\n'+helper+app)
    (ROOT/'small_profiles.json').write_text(json.dumps(profiles, indent=2)+'\n')
    (ROOT/'SmallInvariants.antt').write_text('''from RattleGenerated.Prelude use ThisTarget, ⊤, pos, ◌-◌
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.small.crate.given use rattle_emit_small-given
abbrev pub rattle_emit_small {𝓁} : rattle_emit_small-given {𝓁, _}
rattle_emit_small = record {
'''+'\n'.join(inv)+'\n}\n')


if __name__ == '__main__':
    generate()
