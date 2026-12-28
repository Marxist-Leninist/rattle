#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Pairs of P-256 keys and their ECDH secret, made by the `openssl` command line (3.x), to check
`src/ecdh_p256.rs` against another implementation.

    python3 stack/crypto/outside_ecdh.py 500 > cases.txt
    RATTLE_P256_ECDH_CASES=cases.txt $STACK_OUT/crypto-tests ecdh_p256::tests::openssl_cases_from_a_new_run --nocapture

A line is `da pub_a db pub_b secret`, all hex: the two private keys (32 bytes), the public keys
(`04 || x || y`) and the 32-byte secret that OpenSSL derives from `da` and `pub_b` (and, as the
script checks, from `db` and `pub_a`). The keys are OpenSSL's own random keys, so a run is not
repeatable. Without `openssl` the script prints why on standard error and writes nothing.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile


def openssl(*args):
    return subprocess.run(["openssl", *args], check=True, capture_output=True).stdout


def new_key(directory, name):
    path = os.path.join(directory, name)
    openssl("genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", path)
    text = openssl("pkey", "-in", path, "-noout", "-text").decode().replace("\r\n", "\n")
    # "priv:" and "pub:" are followed by colon-separated hex bytes on indented lines.
    fields = {}
    for name_, body in re.findall(r"^(priv|pub):\s*\n((?:[ \t]+[0-9a-f:]+\n)+)", text, re.M):
        fields[name_] = re.sub(r"[^0-9a-f]", "", body)
    d = fields["priv"][-64:]  # OpenSSL puts a 00 in front when the top bit is set
    assert len(d) == 64 and len(fields["pub"]) == 130 and fields["pub"].startswith("04"), text
    return path, d, fields["pub"]


def main():
    if shutil.which("openssl") is None:
        print("outside_ecdh.py: skipped, there is no openssl command on this machine", file=sys.stderr)
        return 0
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(count):
            a_path, a_d, a_pub = new_key(tmp, "a.pem")
            b_path, b_d, b_pub = new_key(tmp, "b.pem")
            ab = openssl("pkeyutl", "-derive", "-inkey", a_path, "-peerkey", b_path)
            ba = openssl("pkeyutl", "-derive", "-inkey", b_path, "-peerkey", a_path)
            assert ab == ba and len(ab) == 32
            print(a_d, a_pub, b_d, b_pub, ab.hex())
    print("outside_ecdh.py: %d pairs made by %s" % (count, openssl("version").decode().strip()), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
