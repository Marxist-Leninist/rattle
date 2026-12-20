# SPDX-License-Identifier: Apache-2.0
"""Reference truth table and linear extensions of the two ordered event pairs."""
from itertools import product, permutations
import json

def generate():
    lines, table = [], []
    for mask, bits in enumerate(product((False, True), repeat=5)):
        i, w, p, n, k = bits
        value = (p or n) and (i or (w and k))
        args = ', '.join(str(x).lower() for x in bits)
        cond = ('!' if value else '') + 'signal_pending_state(' + args + ')'
        lines.append('    if ' + cond + ' { return ' + str(mask + 1) + '; }')
        table.append(dict(bits=list(map(int,bits)), expect=int(value)))
    orders = []
    for s,p,rs,rp in permutations(range(4)):
        if s < rp and p < rs:
            result = 1 if p < rp else 2
            assert result == 1 or s < rs
            args = f'{s}, {p}, {rs}, {rp}'
            orders.append(dict(ranks=[s,p,rs,rp], expect=result))
            lines.append('    if observed(' + args + ') != ' + str(result) +
                         ' { return ' + str(32 + len(orders)) + '; }')
    assert len(orders) == 6 and len(table) == 32
    return '\n'.join(lines)+'\n    0\n}\n', dict(signals=table, orders=orders)

if __name__ == '__main__':
    print(json.dumps(generate()[1],indent=2))
