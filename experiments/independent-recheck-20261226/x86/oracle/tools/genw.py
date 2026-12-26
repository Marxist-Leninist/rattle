# Wrapper variants: the published functions stay byte-identical; main is replaced by guarded extern "C" wrappers
# (no `requires`, so a foreign caller needs no promise) and a main that makes the authors' witness calls through them.
from pathlib import Path
X = Path('<work>/x86')
Q = X/'c2/rattle/experiments/x86-integer-semantics/qualification'
lib = (Q/'checked-v3/Lib.antt').read_text()
def split(src):
    k = src.index('#[total]\nfn main() -> u8 {'); return src[:k], src[k:]
H = '#[total]\n#[unsafe(no_mangle)]\npub extern "C" fn '
def w3(name, guard, bound, ens):
    e = ''.join(f' ensures {n} {{ {guard} → {x} }}\n' for n, x in ens)
    return f'{H}x_{name}(a:u64,b:u64,c:u64) -> u64\n{e}{{ if a < {bound} && b < {bound} && c < 2 {{ {name}(a,b,c) }} else {{ 0 }} }}\n'
sem = (Q/'checked-v3/semantics.rt').read_text(); head, main = split(sem)
out = head
for n, B, body in [('addcarry8', 256, 'a + b + c'), ('subborrow8', 256, '256 + a - b - c'), ('addcarry16', 65536, 'a + b + c'), ('subborrow16', 65536, '65536 + a - b - c'),
                   ('addcarry32', 4294967296, 'a + b + c'), ('subborrow32', 4294967296, '4294967296 + a - b - c')]:
    out += w3(n, f'a < {B} × b < {B} × c < 2', B, [('exact', f'result ≡ {body}')])
out += f'{H}x_write_al(root:u64,v:u64) -> u64\n ensures low {{ v < 256 → result % 256 ≡ v }}\n ensures upper {{ v < 256 → result / 256 ≡ root / 256 }}\n{{ if v < 256 {{ write_al(root,v) }} else {{ 0 }} }}\n'
out += f'{H}x_write_ax(root:u64,v:u64) -> u64\n ensures low {{ v < 65536 → result % 65536 ≡ v }}\n ensures upper {{ v < 65536 → result / 65536 ≡ root / 65536 }}\n{{ if v < 65536 {{ write_ax(root,v) }} else {{ 0 }} }}\n'
out += f'{H}x_write_eax(v:u64) -> u64\n ensures exact {{ v < 4294967296 → result ≡ v }}\n{{ if v < 4294967296 {{ write_eax(v) }} else {{ 0 }} }}\n'
out += f'{H}x_write_ah(root:u64,v:u64) -> u64\n ensures low {{ v < 256 → result % 256 ≡ root % 256 }}\n ensures field {{ v < 256 → (result / 256) % 256 ≡ v }}\n ensures upper {{ v < 256 → result / 65536 ≡ root / 65536 }}\n{{ if v < 256 {{ write_ah(root,v) }} else {{ 0 }} }}\n'
m = main.replace('#[total]\nfn main() -> u8 {', 'pub fn main() -> u8 {')
for n in ['addcarry8', 'subborrow8', 'addcarry16', 'subborrow16', 'addcarry32', 'subborrow32', 'write_al', 'write_ax', 'write_eax', 'write_ah']:
    assert m.count(n + '(') == 1, n; m = m.replace(n + '(', 'x_' + n + '(')
out += m
assert out.startswith(head) and head == sem[:len(head)]
(X/'b/v3w/semantics.rt').write_text(out); (X/'b/v3w/Lib.antt').write_text(lib)

fl = (Q/'flags-v1/flags.rt').read_text(); head, main = split(fl)
out = head
G = 'a < 256 × b < 256 × c < 2'
for n, body in [('carry8', '(a + b + c) / 256'), ('borrow8', '1 - (256 + a - b - c) / 256'), ('auxadd8', '(a % 16 + b % 16 + c) / 16'), ('auxsub8', '1 - (16 + a % 16 - b % 16 - c) / 16')]:
    out += w3(n, G, 256, [('exact', f'result ≡ {body}'), ('bit', 'result < 2')])
out += w3('overflow_add8', G, 256, []) + w3('overflow_sub8', G, 256, [])
P = '(r % 2 + (r / 2) % 2 + (r / 4) % 2 + (r / 8) % 2 + (r / 16) % 2 + (r / 32) % 2 + (r / 64) % 2 + (r / 128) % 2) % 2'
def w1(name, par, bound, ens):
    e = ''.join(f' ensures {n} {{ {x} }}\n' for n, x in ens)
    return f'{H}x_{name}({par}:u64) -> u64\n{e}{{ if {par} < {bound} {{ {name}({par}) }} else {{ 0 }} }}\n'
out += w1('sign8', 'r', 256, [('exact', 'r < 256 → result ≡ r / 128')])
out += w1('zero8', 'r', 256, [('z', 'r ≡ 0 → result ≡ 1'), ('nz', '1 ≤ r × r < 256 → result ≡ 0')])
out += w1('parity8', 'r', 256, [('exact', f'r < 256 → result ≡ 1 - ({P})')])
out += w1('signed_bias8', 'r', 256, [('exact', 'r < 256 → result ≡ (r + 128) % 256')])
out += w1('overflow_shifted', 's', 512, [('lo', 's < 128 → result ≡ 1'), ('hi', '384 ≤ s × s < 512 → result ≡ 1'), ('mid', '128 ≤ s × s < 384 → result ≡ 0')])
m = main.replace('#[total]\nfn main() -> u8 {', 'pub fn main() -> u8 {')
import re
for n in ['carry8', 'borrow8', 'auxadd8', 'auxsub8', 'sign8', 'zero8', 'parity8', 'overflow_add8', 'overflow_sub8']:
    m2 = re.sub(r'(?<![a-z_])' + n + r'\(', 'x_' + n + '(', m); assert m2 != m, n; m = m2
out += m
assert out.startswith(head) and head == fl[:len(head)]
(X/'b/flw/flags.rt').write_text(out); (X/'b/flw/Lib.antt').write_text(lib)
print('ok')
