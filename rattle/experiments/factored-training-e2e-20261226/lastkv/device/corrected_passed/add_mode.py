"""Exact pinned Rattle emitter extension; no assembler or compiler invoked.
The output is source, not a verified executable. All existing modes preserved.
"""
import hashlib,sys,pathlib
BASE_SHA='8f418b9ba18b4cdb2de6fd8e7d84094ae374a66736930dc04b07ac0a08083b0a'

def extend(raw):
    assert hashlib.sha256(raw).hexdigest()==BASE_SHA,'unexpected source revision'
    src=raw.decode('utf-8')
    def once(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    once('//!   - mode 99:', '//!   - mode 4: `rgpu_tensor_f32`    out[i] = RN(RN(a*x[i]) + RN(b*z[i])) (LastKV normalized partition mix, separate rounding)\n//!   - mode 99:')
    once('requires { mode < 4 }\n    ensures range { 15 ≤ result × result ≤ 17 }','requires { mode < 5 }\n    ensures range { 15 ≤ result × result ≤ 17 }')
    once('else if mode == 2 { 16 }','else if mode == 2 || mode == 4 { 16 }')
    once('fn emit_fp32_kernel_cubin(mode: u64)\n    requires { mode < 4 }','fn emit_fp32_kernel_cubin(mode: u64)\n    requires { mode < 5 }')
    once('    } else {\n        // rgpu_sqdiff_f32:', '''    } else if mode == 4 {
        // LastKV mix: both page outputs are already normalized; a,b are
        // host-computed FP32 weights from their stable partition masses.
        // Separate FMUL, FMUL, FADD: no FFMA. Control schedule still needs
        // independent ISA/disassembler and actual physical GPU qualification.
        emit_insn(imm_word(0x7802, 7, 0, 4),        top_word(0x000fca, 0x0000000f00));
        emit_insn(const_word(0x7625, 2, 6, 0x168),  top_word(0x000fc8, 0x00078e0007));
        emit_insn(const_word(0x7625, 4, 6, 0x170),  top_word(0x000fc8, 0x00078e0007));
        emit_insn(imm_word(0x7381, 2, 2, 0),        top_word(0x000ea8, 0x00001ee900));
        emit_insn(imm_word(0x7381, 4, 4, 0),        top_word(0x000ee2, 0x00001ee900));
        emit_insn(const_word(0x7625, 6, 6, 0x160),  top_word(0x000fc8, 0x00078e0007));
        emit_insn(const_word(0x7a20, 9, 2, 0x178),  top_word(0x004fc8, 0x0000400000));
        emit_insn(const_word(0x7a20, 4, 4, 0x17c),  top_word(0x008fc8, 0x0000400000));
        emit_insn(fadd_neg_word(0x7221, 9, 9, 4, 0),top_word(0x000fc8, 0x0000000000));
    } else {
        // rgpu_sqdiff_f32:''')
    once('if mode >= 4 {\n        return 2;','if mode >= 5 {\n        return 2;')
    return src.encode('utf-8')

if __name__=='__main__':
    raw=pathlib.Path(sys.argv[1]).read_bytes();out=extend(raw)
    pathlib.Path(sys.argv[2]).write_bytes(out);print(hashlib.sha256(out).hexdigest())
