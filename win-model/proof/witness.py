# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit executable-specific obligations for the repository's AnTT models."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
import subprocess

from machine import require, sha

REPO = Path(__file__).resolve().parents[2]

DECODE_HEAD = """-- The decoder must consume all the bytes of each instruction.
use X86.Config.Feature.{bmi2, cmov}
use X86.Decode.Encodable.{decodeBytes}
use X86.Encode.Portable.{baseline}
use X86.Init.{Bool, false, true, Option, some, none, [], refl, ◌#◌, ◌∷◌, ◌≡◌}
use X86.Proofs.Unfold
use X86.State.Mode.{Mode}
use X86.Syntax.Instr.{Instr}

unfoldable pub decoded : Option Instr → Bool
decoded (some _) = true
decoded none = false
"""


def write(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")


def project(path, name, mounts):
    path.mkdir(parents=True, exist_ok=False)
    (path / "src").mkdir()
    cfg = {
        "name": name,
        "src": "src",
        "mounts": {k: Path(os.path.relpath(v, path)).as_posix() for k, v in mounts.items()},
        "native-extensions": ["nat"],
    }
    write(path / "antt-project.json", json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")


def array(xs):
    return "[ " + ", ".join(map(str, xs)) + " ]" if xs else "[]"


def decode_project(image, path, repo=REPO):
    project(path, "WinCheck", {"X86": repo / "x86-model/x86/antt"})
    unique = {}
    for pc, i in sorted(image.decoded.items()):
        unique.setdefault(image.mapped(pc, i.len), []).append(pc)
    require(bool(unique), "empty code manifest")
    text = DECODE_HEAD
    for blob, addresses in unique.items():
        label = "at_%x" % addresses[0]
        text += "\n-- RVAs " + ", ".join(hex(a) for a in addresses) + "\n"
        raw = array(["%d # 8" % b for b in blob])
        text += f"pub {label} : decoded (decodeBytes (baseline Mode.long64 [ bmi2, cmov ]) {raw}) ≡ true\n"
        text += "unfolding decoded bmi2 cmov X86.Proofs.Unfold.all\n"
        text += label + " = refl\n"
    write(path / "src/Lib.antt", text)
    return dict(instructions=len(image.decoded), encodings=len(unique), source=sha(text.encode()))


def loader_project(image, path, repo=REPO):
    """Give the PE model its inputs plus the exact code bytes the proof uses.

    The projection retains all header and directory pages seen by WinLoad.
    The executable bytes in the proof are taken directly from the PE as
    mapped by those headers. Unexamined bytes outside these ranges are zero
    in this particular AnTT witness. The receipt hashes the entire real file.
    """
    module_path = REPO / "win-model/win-load/trace/check_image.py"
    spec = importlib.util.spec_from_file_location("winload_template", module_path)
    template = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(template)
    lib = repo / "antt/lib"
    project(
        path,
        "CheckedImage",
        {"WinLoad": repo / "win-model/win-load/antt", "std": lib, "native": lib / "native"},
    )
    parts = []
    data = image.data
    kept, _ = template.ranges(data)

    def add(at, b):
        if b:
            parts.append("piece " + str(at) + " (" + " ∷ ".join(map(str, b)) + " ∷ [])")

    for start, stop in kept:
        for pos in range(start, stop, template.RUN):
            add(pos, data[pos : min(stop, pos + template.RUN)].rstrip(b"\0"))
    offsets = sorted(image.owners)
    require(offsets, "empty witness")
    lo, end, raw = image.code
    first = offsets[0]
    prev = first - 1
    for pc in offsets + [end + 1]:
        if pc != prev + 1 or pc - first == template.RUN:
            add(raw + first - lo, image.mapped(first, prev + 1 - first))
            first = pc
        prev = pc
    text = template.HEAD.format(
        notes="-- Headers, directory pages, and checked instructions.",
        size=len(data),
        pieces="\n  ∷ ".join(parts),
        names=template.NAMES.strip(),
    )
    text = text.replace("    Image, inTable", "    Image, Slot, Section, inTable")

    def slot(rva, dll, name):
        return "record { rva = %d; dll = %s; function = %s }" % (
            rva,
            array(dll.encode("ascii")),
            array(name.encode("ascii")),
        )

    # Compare the result to the ordered, independently parsed list. Preserve
    # DLL case (the WinLoad model works with bytes, not normalized names).
    import pefile

    original = pefile.PE(data=data, fast_load=True)
    original.parse_data_directories(directories=[1])
    slots = [
        slot(i.address - image.base, lib.dll.decode("ascii"), i.name.decode("ascii"))
        for lib in original.DIRECTORY_ENTRY_IMPORT
        for i in lib.imports
    ]
    require(len(slots) == len(image.imports), "slot count disagreement")
    fields = [
        ("entry", "ℕ", "0", str(image.entry)),
        ("tableAt", "ℕ", "0", str(image.iat)),
        ("tableSize", "ℕ", "0", str(image.iat_size)),
        ("slots", "List Slot", "[]", array(slots)),
        (
            "sections",
            "List Section",
            "[]",
            array(
                [
                    "record { rva = %d; memory = %d; offset = %d; raw = %d; flags = %d }"
                    % (
                        s.VirtualAddress,
                        s.Misc_VirtualSize,
                        s.PointerToRawData,
                        s.SizeOfRawData,
                        s.Characteristics,
                    )
                    for s in original.sections
                ]
            ),
        ),
    ]
    for field, typ, fallback, expected in fields:
        text += f"""
unfoldable pub get_{field} : Result Image → {typ}
get_{field} (Result.accepted img) = img.{field}
get_{field} (Result.refused _) = {fallback}

pub known_{field} : get_{field} (parse image) ≡ {expected}
unfolding get_{field} {template.NAMES.strip()}
known_{field} = refl
"""
    text = text.replace("pub known_", "known_")
    write(path / "src/Lib.antt", text)
    return dict(addresses=len(offsets), slots=len(slots), source=sha(text.encode()))


def run_antt(antt, path, log):
    result = subprocess.run(
        [str(antt), "check", "--no-cache", str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=1800,
    )
    output = result.stdout.decode("utf-8", errors="replace")
    write(log, output)
    require(
        result.returncode == 0
        and "declaration(s) admitted" in output
        and "0 with holes" in output
        and re.search(r"\b[1-9][0-9]* (with holes|rejected|with errors|from the cache ON TRUST)\b", output)
        is None,
        "AnTT refused " + str(path) + "; see " + str(log),
    )
    return dict(result="checked", log_sha256=sha(output.encode()))
