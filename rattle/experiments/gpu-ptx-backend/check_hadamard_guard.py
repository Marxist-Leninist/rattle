"""Independent finite structural audit of the emitted PTX FWHT width gate.
This is not a proof of PTX execution or GPU hardware.
"""
import re,sys
from pathlib import Path

POWERS=[1<<i for i in range(9)]
def validate(text):
    kernel=text[text.index('.entry hadamard_explicit_post_f32'):]
    guard=kernel[:kernel.index('H_WIDTH_OK:')]
    widths=[int(x) for x in re.findall(r'setp\.eq\.u32\s+%p3,\s*%r0,\s*(\d+);\s*@%p3 bra H_WIDTH_OK;',guard)]
    if sorted(widths)!=POWERS or 'bra H_EXIT;' not in guard:
        raise ValueError('not the exact GPU width gate')
    if any(ins in guard for ins in ('ld.global','ld.shared','st.global','st.shared','bar.sync')):
        raise ValueError('memory access or barrier precedes width gate')
    cases=0
    for n in widths:
        h=1
        while h<n:
            partners=[t^h for t in range(n)]
            assert sorted(partners)==list(range(n))
            assert all(0<=p<n and p!=t and partners[p]==t for t,p in enumerate(partners))
            cases+=n
            h*=2
    return cases

def main():
    text=Path(sys.argv[1]).read_text()
    cases=validate(text)
    start=text.index('.entry hadamard_explicit_post_f32')
    orig=text[start:]
    for bad in [
        orig.replace('setp.eq.u32 %p3, %r0, 256;', 'setp.eq.u32 %p3, %r0, 512;',1),
        orig.replace('bra H_EXIT;', '',1),
        orig.replace('H_WIDTH_OK:', 'ld.shared.f32 %f1, [%rd6];\nH_WIDTH_OK:',1),
    ]:
        if bad==orig:raise AssertionError('mutant not applied')
        try:validate(bad)
        except ValueError:pass
        else:raise AssertionError('invalid guard accepted')
    print(f'PTX structural guard: 9 widths, {cases} lane/stage cases, 3/3 negative controls rejected.')
if __name__=='__main__':main()
