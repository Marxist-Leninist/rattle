#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate an experimental scalar overlay for the exact Boros source revision."""
from pathlib import Path
import argparse
import hashlib

EXPECTED = '3961ff774404a52ad0f72504835da0957980dc0863c650ba34390c5afe632a63'

def replace_body(text, signature, new):
    start=text.index(signature)
    # Every Boros item body starts on a new, unindented line after its contracts.
    start=text.index("\n{\n",start)+1
    end=text.index("\n}\n",start)+2
    return text[:start]+new+text[end:]

def convert(src):
    p=src/'rattle/linalg/src/lib.rt'
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED:
        raise ValueError("Boros linalg source hash differs from the pinned revision")
    s=raw.decode("utf-8")
    s=replace_body(s,"pub fn bounded(", """{
    let mut i = 0;
    while i < xs.len() {
        if !(xs[i].abs() <= limit) { return false; }
        i += 1;
    }
    true
}""")
    s=replace_body(s,"pub fn matmul_lanes(", """{
    matmul(a, b, m, k, n)
}""")
    s=replace_body(s,"pub fn append_matmul_lanes(", """{
    product(a, b, m, k, n, false, prefix)
}""")
    s=replace_body(s,"fn product(", """{
    let _ = lanes;
    let mut out = prefix;
    let mut row = 0;
    while row < m {
        let mut col = 0;
        while col < n {
            let mut acc = 0.0;
            let mut t = 0;
            while t < k {
                acc = acc + a[row * k + t] * b[t * n + col];
                t += 1;
            }
            out.push(acc);
            col += 1;
        }
        row += 1;
    }
    out
}""")
    p.write_text(s,encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disposable_boros_copy",type=Path)
    a=parser.parse_args()
    convert(a.disposable_boros_copy)
