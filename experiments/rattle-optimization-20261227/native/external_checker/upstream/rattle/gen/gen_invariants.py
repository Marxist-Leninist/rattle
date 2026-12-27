#!/usr/bin/env python3
"""gen_invariants.py -- writes Invariants.antt for cubincheck.rt: one record per function with loops,
an invariant and a measure for every labelled loop. Only facts about variables that a loop changes
are stated (RATTLE_NOTES.md 4.4); everything else is known to the goals already.

usage: python3 -I gen_invariants.py cubincheck.rt Invariants.antt
It checks that the labels of every function in the source match the table below exactly."""
import re
import sys

T = '⊤'
L = {
    'str_eq': [('cmp', T, '65536 - s.k')],
    'str_len': [('sl', T, '65536 - s.k')],
    'kname_ok': [('kn', T, '65536 - s.k')],
    'find_role': [('fr', T, 's.shnum - s.i')],
    'companion': [('cp', T, 's.shnum - s.j')],
    'text_of': [('tx', T, 's.shnum - s.j')],
    'n_kernels': [('nk', '(s.cnt ≤ s.i) × (s.i ≤ 256)', 's.shnum - s.i')],
    'kernel_sec': [('ks', 's.cnt ≤ s.i', 's.shnum - s.i')],
    'zero_range': [('zr', T, 's.bc - s.p')],
    'section_sym': [('ss', T, 's.ns - s.k')],
    'count_entries': [('ce', '(s.cnt ≤ s.k) × (s.k ≤ 4096)', 's.ns - s.k')],
    'internal_at': [('ia', T, 's.ns - s.m')],
    'inside_internal': [('ii', T, 's.ns - s.m')],
    'n_internal': [('ni', '(s.cnt ≤ s.m) × (s.m ≤ 4096)', 's.ns - s.m')],
    'find_attr': [('fa', T, 's.nc - s.p')],
    'count_attr': [('ca', 's.cnt ≤ s.p', 's.nc - s.p')],
    'grec_value': [('gv', T, 's.ng - s.p')],
    'has_grec': [('hg', T, 's.ng - s.p')],
    'kp_find': [('kf', T, 's.nc - s.p')],
    'g2_sections': [('secs', 's.prev_end ≤ 131073', 's.shnum - s.i'),
                    ('pads', 's.pe ≤ 131073', 's.shnum - s.j')],
    'g3a': [('names', T, 's.shnum - s.i'), ('roles', T, 's.shnum - s.i3'), ('uq1', T, 's.shnum - s.a'),
            ('uq2', T, 's.shnum - s.b'), ('mand', T, '9 - s.r')],
    'g3b': [('attrs', T, 's.shnum - s.i'), ('kern', T, 's.shnum - s.t')],
    'chk317': [('prev', T, 's.kc - s.q')],
    'g3d': [('syms', T, 's.nsym - s.k')],
    'g3e': [('k320', T, 's.shnum - s.t'), ('k321', T, 's.shnum - s.c')],
    'rel_find': [('rf', T, 's.nr - s.j')],
    'cie_at': [('ca', T, 's.lim - s.q')],
    'fde_func': [('ff', '(s.cnt ≤ s.m) × (s.found ≤ 4096)', 's.ns - s.m')],
    'fde_range': [('fr1', T, 's.ns - s.m'), ('fr2', T, 's.ns - s.m2')],
    'fde_count': [('fc', '(s.cnt ≤ s.p) × (s.p ≤ 65536)', 's.dsc - s.p')],
    'fde_at': [('fa', T, 's.dsc - s.p')],
    'in_cie_body': [('cb', T, 's.dsc - s.p')],
    'dframe_ok': [('df', T, 's.dsc - s.p'), ('cnt', T, 's.ns - s.k'), ('unused', T, 's.nr - s.j')],
    'g4': [('r403', T, 's.nrel - s.j'), ('p1', T, 's.nrel - s.a'), ('p2', T, 's.nrel - s.b'),
           ('r405', T, 's.nrel - s.j5')],
    'info_parse': [('ip', T, 's.nc - s.p')],
    'dup_conflict': [('dc', T, 's.pc - s.q')],
    'g5c': [('gc', T, 's.ng - s.p')],
    'g5d': [('gd', T, 's.nsym - s.k')],
    'dup_attr': [('d1', T, 's.nc - s.p'), ('d2', T, 's.p - s.q')],
    'offsets_ok': [('ol', T, 's.m - s.e')],
    'coop_lists_ok': [('zm', T, 's.m - s.e')],
    'g5': [('pb', T, 's.shnum - s.t'), ('pe', T, 's.shnum - s.t2')],
    'kp_fields_ok': [('k4', T, 's.nc - s.p')],
    'kp_seen_before': [('kb', T, 's.pc - s.r')],
    'kp_ordinals_ok': [('k5', T, 's.nc - s.p')],
    'kp_layout': [('k6', 's.prev ≤ 81920', 's.nkc - s.q')],
    'g6': [('kk6', T, 's.shnum - s.t')],
    'first_nobits': [('fnb', T, 's.shnum - s.i')],
    'nobits_sum': [('nbs', '(s.sum ≤ s.i * 65537) × (s.i ≤ 256)', 's.shnum - s.i')],
    'has_alloc': [('ha', T, 's.shnum - s.i')],
    'alloc_lo': [('alo', 's.lo ≤ 65537', 's.shnum - s.i')],
    'alloc_hi': [('ahi', 's.hi ≤ 131073', 's.shnum - s.i')],
    'alloc_layout_ok': [('lay', T, 's.shnum - s.i')],
    'cuinfo_ok': [('cu', T, 's.shnum - s.t')],
    'scan_top': [('st', T, 's.nw - s.w')],
    'scan_base': [('sb', T, 's.nw - s.w')],
    'scan_decode': [('sd', T, 's.nw - s.w')],
    'scan_guard': [('sg', T, 's.nw - s.w')],
    'regs_ok': [('ro', T, '4 - s.s')],
    'scan_regs': [('sr', T, 's.nw - s.w')],
    'word_e': [('we', 's.mx ≤ 259', '4 - s.s')],
    'max_e': [('me', 's.mx ≤ 259', 's.nw - s.w')],
    'exits_match': [('ex', T, 's.nwc - s.w')],
    'bar_used': [('bu', 's.mx ≤ 16', 's.nw - s.w')],
    'param_covers': [('pcv', T, 's.nc - s.p')],
    'cbank_ok': [('cbk', T, 's.nw - s.w')],
    'shared_ok': [('sho', T, 's.nw - s.w')],
    'branches_ok': [('br', T, 's.nwc - s.w')],
    'listed': [('li', T, 's.m - s.e')],
    'coop_ok': [('c1', T, 's.m - s.e'), ('c2', T, 's.nwc - s.w')],
    'g7': [('g7t', T, 's.shnum - s.t')],
    'bar_id_used': [('bi', T, 's.nw - s.w')],
    'bar_ids_count': [('bc', '(s.c ≤ s.b) × (s.b ≤ 16)', '16 - s.b')],
    'bar_id_elem': [('be', 's.c ≤ s.b', '16 - s.b')],
    'cb_next': [('cn', '(s.best ≤ 1048576) × (s.after ≤ s.best)', 's.nw - s.w')],
    'cbank_count': [('cc', '(s.c ≤ s.after) × (s.after ≤ 1048576)', '1048576 - s.after')],
    'cbank_elem': [('cel', '(s.c ≤ s.after) × (s.after ≤ 1048576)', '1048576 - s.after')],
    'form_count': [('fcn', 's.cnt ≤ s.w', 's.nw - s.w')],
}

src_path, out_path = sys.argv[1:3]
src = open(src_path, encoding='utf-8').read()
# labels per function in the source
found = {}
cur = None
for line in src.splitlines():
    m = re.match(r'^(?:pub extern "C" )?fn ([A-Za-z0-9_]+)\(', line.strip())
    if m and not line.startswith(' '):
        cur = m.group(1)
    for lab in re.findall(r"'([A-Za-z0-9_]+): while ", line):
        found.setdefault(cur, []).append(lab)
want = {f: [x[0] for x in v] for f, v in L.items()}
assert found == want, ({k: v for k, v in found.items() if want.get(k) != v}, {k: v for k, v in want.items() if found.get(k) != v})
assert 'while ' not in re.sub(r"'[A-Za-z0-9_]+: while ", '', src), 'unlabelled loop'

out = ['-- Invariants.antt for cubincheck: generated by gen/gen_invariants.py from its table (do not edit by hand).',
       'from RattleGenerated.Prelude use ThisTarget, ⊤, ◌-◌, ◌+◌, ◌*◌, ◌≤◌, ◌<◌',
       'mod invariants ⦃this_target : ThisTarget⦄ where',
       'from Rattle.cubincheck.crate.given use ' + ', '.join(f + '-given' for f in L),
       '']
for f, loops in L.items():
    out.append('abbrev pub %s {𝓁} : %s-given {𝓁, _}' % (f, f))
    out.append('%s = record {' % f)
    for lab, inv, meas in loops:
        out.append('    %s = λ %s. %s;' % (lab, '_' if inv == T else 's', inv))
        out.append('    %s-measure = λ s. %s;' % (lab, meas))
    out.append('}')
    out.append('')
open(out_path, 'w', encoding='utf-8').write('\n'.join(out))
print('functions with loops:', len(L), 'loops:', sum(len(v) for v in L.values()))
