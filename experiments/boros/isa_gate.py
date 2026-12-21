#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ivy Bridge admission gate for a linked x86-64 ELF that still has its symbol table.

Fails if any instruction in any function needs a CPU feature that an Intel Core i5-3330
(Ivy Bridge) lacks: AVX2, FMA, BMI1, BMI2, LZCNT, MOVBE, ADX, AVX-512 and later extensions.

LZCNT and TZCNT matter most: on older processors they do not fault. They run as BSR and BSF
and silently return different results, so a run that "works" on the i5 proves nothing unless
this static check is also clean.

What is checked, so that the answer does not depend on which code a test run reaches:
  * every byte of every FUNC symbol in an executable section decodes, end to end, with no
    gap, overlap or undecodable byte;
  * no decoded instruction needs a missing feature, and none is the marked trap that the
    legacy lane compiles in place of a fused multiply-add;
  * every direct jump and call lands on the start of a decoded instruction in a function,
    or on an INT3 padding byte, which only stops the program; the entry point is decoded.
Bytes of executable sections outside every function symbol are the compiler's inline tables
and padding. They are counted, not decoded; nothing above can transfer control to them
directly. Indirect calls and jumps are not resolved.

This is an admission check on the linked bytes, not a proof about the executable.

Usage: isa_gate.py [--json OUT] [--expect-fail] ELF...
"""
import argparse
import bisect
import json
import re
import struct
import subprocess
import sys
from collections import Counter, defaultdict

# Features present on Ivy Bridge are simply not listed. Everything below is absent there.
EXACT = {
    "BMI1": {"andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt"},
    "BMI2": {"bzhi", "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx"},
    "LZCNT": {"lzcnt"},
    "MOVBE": {"movbe"},
    "ADX": {"adcx", "adox"},
    "RDSEED": {"rdseed"},
    "RTM": {"xbegin", "xend", "xabort", "xtest"},
    "SHA": {"sha1rnds4", "sha1nexte", "sha1msg1", "sha1msg2", "sha256rnds2", "sha256msg1", "sha256msg2"},
    "PRFCHW": {"prefetchw", "prefetchwt1"},
    "CLFLUSHOPT": {"clflushopt"},
    "CLWB": {"clwb"},
    "XSAVEC_XSAVES": {"xsavec", "xsavec64", "xsaves", "xsaves64", "xrstors", "xrstors64"},
    "INVPCID": {"invpcid"},
    "RDPID": {"rdpid"},
    "PKU": {"rdpkru", "wrpkru"},
    "GFNI": {"gf2p8affineqb", "gf2p8affineinvqb", "gf2p8mulb",
             "vgf2p8affineqb", "vgf2p8affineinvqb", "vgf2p8mulb"},
    "WAITPKG": {"tpause", "umwait", "umonitor"},
    "MOVDIR": {"movdiri", "movdir64b"},
    "SERIALIZE": {"serialize"},
    "CET": {"incsspd", "incsspq", "rdsspd", "rdsspq", "saveprevssp", "rstorssp", "wrssd", "wrssq"},
    "AVX2": {
        "vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq", "vbroadcasti128",
        "vinserti128", "vextracti128", "vperm2i128", "vpermd", "vpermq", "vpermps", "vpermpd",
        "vpblendd", "vpsllvd", "vpsllvq", "vpsrlvd", "vpsrlvq", "vpsravd",
        "vpmaskmovd", "vpmaskmovq",
        "vgatherdps", "vgatherdpd", "vgatherqps", "vgatherqpd",
        "vpgatherdd", "vpgatherdq", "vpgatherqd", "vpgatherqq",
    },
}
BY_MNEMONIC = {m: feature for feature, names in EXACT.items() for m in names}

# VEX integer forms that exist for 256-bit registers in AVX itself.
AVX1_YMM_VP = {"vptest", "vpermilps", "vpermilpd", "vperm2f128"}
FMA = re.compile(r"^vf(n)?m(add|sub)(sub|add)?\d{3}[ps][sd]$")
AVX512_OPERAND = re.compile(r"\bzmm\d+\b|\b[xy]mm(1[6-9]|2\d|3[01])\b|\{k[0-7]\}|\bk[0-7]\b|\{1to\d+\}|\{[rs][ndu]e?-sae\}|\{sae\}")
YMM = re.compile(r"\bymm\d+\b")
XMM_ONLY_SOURCE = re.compile(r",\s*xmm\d+\s*$")
LINE = re.compile(r"^\s*([0-9a-f]+):\t([0-9a-f ]+?)\s*\t(.*)$")
TARGET = re.compile(r"^([0-9a-f]+) <")
TRANSFER = re.compile(r"^(call|jmp|j[a-z]+|loop[a-z]*)$")
# What the legacy lane loads right after the trap that stands for a fused multiply-add.
FUSED_MARKER = "0x4c4547414359464d"
SYMBOL = re.compile(r"^[0-9a-f]+ <(.*)>:$")
PREFIXES = {"rep", "repz", "repe", "repnz", "repne", "lock", "notrack", "bnd", "data16", "addr32",
            "cs", "ds", "es", "fs", "gs", "ss", "rex", "rex.w", "rex.r", "rex.x", "rex.b",
            "rex.wr", "rex.wx", "rex.wb", "rex.rx", "rex.rb", "rex.xb", "rex.wrx", "rex.wrb",
            "rex.wxb", "rex.rxb", "rex.wrxb", "xacquire", "xrelease"}


def classify(mnemonic, operands):
    """Returns the missing feature that this instruction needs, or None."""
    if mnemonic == "(bad)":
        return "UNDECODED"
    if mnemonic == "movabs" and operands.replace(" ", "").endswith("," + FUSED_MARKER):
        return "FUSED_TRAP"
    if AVX512_OPERAND.search(operands):
        return "AVX512"
    if mnemonic in BY_MNEMONIC:
        return BY_MNEMONIC[mnemonic]
    if FMA.match(mnemonic):
        return "FMA"
    if mnemonic.startswith("v"):
        has_ymm = bool(YMM.search(operands))
        if has_ymm and mnemonic.startswith("vp") and mnemonic not in AVX1_YMM_VP:
            return "AVX2"
        if has_ymm and mnemonic in ("vmpsadbw", "vmovntdqa"):
            return "AVX2"
        # A register source for these broadcasts arrived with AVX2. AVX has only the memory form.
        if mnemonic in ("vbroadcastss", "vbroadcastsd") and XMM_ONLY_SOURCE.search(operands):
            return "AVX2"
        if mnemonic.startswith(("vaes", "vpclmul")) and has_ymm:
            return "VAES_VPCLMULQDQ"
        if mnemonic.startswith(("vpdp", "vpmadd52")):
            return "AVX_VNNI_IFMA"
    return None


def split_instruction(text):
    text = text.split("#", 1)[0].strip()
    words = text.split(None, 1)
    while words and words[0] in PREFIXES and len(words) > 1:
        words = words[1].split(None, 1)
    if not words:
        return "", ""
    return words[0], (words[1] if len(words) > 1 else "")


def functions_of(path):
    """Returns (ranges of FUNC symbols in executable sections, entry point, executable bytes,
    and a function that reads the byte at an address in an executable section)."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"{path} is not a little-endian ELF64 file")
    entry, = struct.unpack_from("<Q", data, 24)
    shoff, = struct.unpack_from("<Q", data, 40)
    shentsize, shnum, _ = struct.unpack_from("<HHH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    executable = {i for i, section in enumerate(sections) if section[2] & 4}
    ranges = set()
    for section in sections:
        if section[1] != 2:  # SHT_SYMTAB
            continue
        strings = sections[section[6]]
        for offset in range(section[4], section[4] + section[5], 24):
            name, info, _, index, value, size = struct.unpack_from("<IBBHQQ", data, offset)
            if info & 15 == 2 and index in executable and size:
                end = data.index(b"\0", strings[4] + name)
                ranges.add((value, value + size, data[strings[4] + name:end].decode("utf-8", "replace")))
    if not ranges:
        raise ValueError(f"{path} has no function symbols; the gate needs an unstripped file")

    def byte_at(address):
        for i in executable:
            _, _, _, start, offset, size = sections[i][:6]
            if start <= address < start + size:
                return data[offset + address - start]
        return None

    return sorted(ranges), entry, sum(sections[i][5] for i in executable), byte_at


def scan(path):
    ranges, entry, executable_bytes, byte_at = functions_of(path)
    starts = [start for start, _, _ in ranges]
    out = subprocess.run(
        ["objdump", "-d", "-z", "-M", "intel", "-w", path],
        check=True, capture_output=True, text=True,
    ).stdout
    total = 0
    by_feature = Counter()
    by_symbol = defaultdict(Counter)
    samples = defaultdict(list)
    decoded = set()
    transfers = []
    reached = {}

    def reject(feature, symbol, text):
        by_feature[feature] += 1
        by_symbol[symbol][feature] += 1
        if len(samples[feature]) < 4:
            samples[feature].append(text)

    for line in out.splitlines():
        found = LINE.match(line)
        if not found:
            continue
        address, length = int(found.group(1), 16), len(found.group(2).split())
        at = bisect.bisect_right(starts, address) - 1
        if at < 0 or address >= ranges[at][1]:
            continue  # An inline table or padding between functions.
        start, end, symbol = ranges[at]
        where = f"{address:x} <{symbol}>"
        if address != reached.get(at, start):
            reject("MISALIGNED", symbol, f"{where} does not follow the instruction before it")
        if address + length > end:
            reject("MISALIGNED", symbol, f"{where} runs past the end of its function")
        reached[at] = address + length
        decoded.add(address)
        mnemonic, operands = split_instruction(found.group(3))
        if not mnemonic:
            continue
        total += 1
        feature = classify(mnemonic, operands)
        if feature:
            reject(feature, symbol, f"{where} {mnemonic} {operands}".strip())
        target = TARGET.match(operands) if TRANSFER.match(mnemonic) else None
        if target:
            transfers.append((where, mnemonic, int(target.group(1), 16)))

    for at, (start, end, symbol) in enumerate(ranges):
        # Two symbols may name the same code; the later one is then never the one that is reached.
        if reached.get(at, start) != end and not (at and ranges[at - 1][1] >= end):
            reject("MISALIGNED", symbol, f"{start:x} <{symbol}> was decoded to {reached.get(at, start):x}, not {end:x}")
    to_padding = 0
    for where, mnemonic, target in transfers:
        if target in decoded:
            continue
        if byte_at(target) == 0xCC:
            to_padding += 1  # The label at the end of a function. Reaching it stops the program.
        else:
            reject("STRAY_TRANSFER", where, f"{where} {mnemonic} {target:x} leaves the decoded code")
    if entry not in decoded:
        reject("STRAY_TRANSFER", "entry", f"entry point {entry:x} is not a decoded instruction")
    in_functions = sum(end - start for start, end, _ in ranges)
    return {
        "path": path,
        "functions": len(ranges),
        "instructions": total,
        "function_bytes": in_functions,
        "bytes_outside_functions": executable_bytes - in_functions,
        "direct_transfers": len(transfers),
        "transfers_to_int3_padding": to_padding,
        "rejected": sum(by_feature.values()),
        "by_feature": dict(sorted(by_feature.items())),
        "by_symbol": {name: dict(counts) for name, counts in sorted(by_symbol.items())},
        "samples": dict(samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", help="write the full report here")
    parser.add_argument("--expect-fail", action="store_true",
                        help="succeed only if every file is rejected (a control for the gate itself)")
    parser.add_argument("elf", nargs="+")
    options = parser.parse_args()
    reports = [scan(path) for path in options.elf]
    if options.json:
        with open(options.json, "w", encoding="utf-8") as handle:
            json.dump(reports, handle, indent=1, sort_keys=True)
            handle.write("\n")
    all_clean = True
    all_rejected = True
    for report in reports:
        clean = report["rejected"] == 0
        all_clean &= clean
        all_rejected &= not clean
        verdict = "ADMIT" if clean else "REJECT"
        print(f"{verdict} {report['path']}: {report['instructions']} instructions in "
              f"{report['functions']} functions, {report['direct_transfers']} direct transfers checked, "
              f"{report['bytes_outside_functions']} table and padding bytes not decoded; "
              f"{report['rejected']} rejected {report['by_feature'] or ''}")
        if not clean:
            worst = sorted(report["by_symbol"].items(), key=lambda item: -sum(item[1].values()))[:12]
            for name, counts in worst:
                print(f"    {sum(counts.values()):5d}  {name}  {dict(counts)}")
            for feature, lines in report["samples"].items():
                for sample in lines[:2]:
                    print(f"    e.g. [{feature}] {sample}")
    if options.expect_fail:
        return 0 if all_rejected else 1
    return 0 if all_clean else 1


if __name__ == "__main__":
    sys.exit(main())
