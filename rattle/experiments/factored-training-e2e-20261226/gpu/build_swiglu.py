#!/usr/bin/env python3
"""Build the Rattle sm_75 SwiGLU emitter with a checked shared-library verdict.

This uses the user's existing cdylib-verdict toolchain and unchanged core_fma.
The GPU code is emitted as native SASS bytes by proved Rattle code. No CUDA
source, PTX, ptxas, NVRTC, Rust compiler or PyTorch is part of this build.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
BUILD = BASE / 'build'
OUT = BASE / 'out'
BUILD.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
R = os.environ.get('RATTLE_GPU_COMPILER', '/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib')
OLD = Path(os.environ.get('RATTLE_GPU_BASELINE', '/var/tmp/rattle-gpu-full-isa-20261225'))
CORE = Path(os.environ.get('RATTLE_GPU_CORE', str(OLD / 'core_fma')))
PROF = json.loads(Path(os.environ.get('RATTLE_GPU_PROFILE', '/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json')).read_text())
HOST_LOGIC = os.environ.get('RATTLE_GPU_HOST_LOGIC', '/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src')
VCHK = os.environ.get('RATTLE_GPU_CHECKED_LOGIC', '/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh')
HASHES = os.environ.get('RATTLE_GPU_LOGIC_HASHES', '/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes')
CRATE = 'rattle_gpu_full_isa_elf'
SRC = BASE / 'rattle_gpu_swiglu.rt'
resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
logic = ['--checked-logic', VCHK, '--logic-hashes', HASHES]
for name, folder in PROF['logic']:
    logic += ['--logic', f'{name}={folder}']
logic += ['--logic', f'RattleLinuxHost={HOST_LOGIC}']
common = ['--crate-name', CRATE, '--library-crates', 'core']
specs = []
for name in ['Lib', 'GpuFp32RoundingContracts', 'GpuSfuAndDotContracts', 'SassFullIsaV2', 'SwiGLUSm75']:
    path = BASE / ('SpecLib.antt' if name == 'Lib' else name + '.antt')
    specs += ['--spec', f'{name}.antt={path}']
proofs = ['--antt', f'Invariants.antt={BASE}/Invariants.antt', '--antt', f'Lib.antt={BASE}/Lib.antt']
interface = ['--interface', f'{CORE}/core.rti', '--contracts', f'{CORE}/core.contracts']
steps = [
    ('bodies', [R, 'bodies', *common, '--interface', f'{CORE}/core.rti', '--codegen-interface', f'{CORE}/core.rtc', '--output', str(BUILD/'swiglu.rtb'), str(SRC)]),
    ('object', [R, 'object', '-O3', '--no-fallback', '--threads', '1', *common, '--output', str(BUILD/'swiglu.rto'), str(BUILD/'swiglu.rtb')]),
    ('imports', [R, 'imports', '--library', '--crate-name', CRATE, '--output', str(BUILD/'imports.o'), str(CORE/'core.rto'), str(BUILD/'swiglu.rto')]),
    ('shared-image', ['cc', '-shared', '-Wl,-z,nodelete', str(BUILD/'imports.o'), '-pthread', '-o', str(BUILD/'base.so')]),
    ('theorem', [R, 'theorem', '--threads', '1', *common, *interface, *logic, *specs, *proofs, '--output', str(BUILD/'swiglu.theorem'), str(SRC)]),
    ('typing', [R, 'typing', '--threads', '1', *common, *interface, *logic, '--output', str(BUILD/'swiglu.typing'), str(BUILD/'swiglu.theorem')]),
    ('verdict', [R, 'verdict', '-O3', '--no-fallback', '--threads', '1', *common, *logic, '--image', str(BUILD/'base.so'), '--output', str(OUT/'rattle_gpu_swiglu_proved.so'), str(CORE/'core.theorem'), str(BUILD/'swiglu.theorem')]),
]
receipt = {'compiler_sha256': hashlib.sha256(Path(R).read_bytes()).hexdigest(), 'source_sha256': hashlib.sha256(SRC.read_bytes()).hexdigest(), 'steps': []}
if '--theorem-only' in sys.argv:
    steps = [x for x in steps if x[0] == 'theorem']
for label, command in steps:
    started = time.monotonic()
    result = subprocess.run(command, text=True, capture_output=True)
    (BUILD / (label + '.stdout')).write_text(result.stdout)
    (BUILD / (label + '.stderr')).write_text(result.stderr)
    rec = {'stage': label, 'command': command, 'returncode': result.returncode, 'elapsed_s': time.monotonic() - started}
    receipt['steps'].append(rec)
    (OUT / 'build_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(f'{label}: rc={result.returncode} seconds={rec["elapsed_s"]:.3f}', flush=True)
    if result.returncode:
        print(result.stderr[:16000], flush=True)
        raise SystemExit(result.returncode)
if '--theorem-only' in sys.argv:
    raise SystemExit(0)
libpath = OUT / 'rattle_gpu_swiglu_proved.so'
lib = ctypes.CDLL(str(libpath))
lib.rattle_emit_sm75_swiglu_cubin.argtypes = [ctypes.c_void_p]
lib.rattle_emit_sm75_swiglu_cubin.restype = ctypes.c_uint64
lib.rattle_emit_sm75_cubin_v3.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
lib.rattle_emit_sm75_cubin_v3.restype = ctypes.c_uint64
lib.rattle_self_test_all_13_cubins.restype = ctypes.c_uint64
assert lib.rattle_self_test_all_13_cubins() == 13
buf = (ctypes.c_uint8*2984)()
assert lib.rattle_emit_sm75_swiglu_cubin(buf) == 2984
cubin = bytes(buf)
(OUT/'swiglu_sm75.cubin').write_bytes(cubin)
baseline = {}
for mode in range(13):
    assert lib.rattle_emit_sm75_cubin_v3(mode, buf) == 2984
    raw = bytes(buf)
    old = (OLD / 'out' / 'cubins' / f'mode{mode}.cubin').read_bytes()
    assert raw == old, f'Baseline mode {mode} changed'
    (OUT/f'mode{mode}.cubin').write_bytes(raw)
    baseline[str(mode)] = hashlib.sha256(raw).hexdigest()
assert lib.rattle_emit_sm75_cubin_v3(13, buf) == 0
receipt.update({
    'so_sha256': hashlib.sha256(libpath.read_bytes()).hexdigest(),
    'swiglu_cubin_sha256': hashlib.sha256(cubin).hexdigest(),
    'swiglu_cubin_bytes': len(cubin),
    'baseline_13_modes_unchanged_sha256': baseline,
    'original_invalid_mode_13_rejected': True,
    'no_unproved': True, 'no_fallback': True, 'no_ptxas': True,
    'proof_scope': 'Native SASS word sequence full-program semantics and inherited bounds guard under SfuSpec; host emitter safety/length verdict. Physical SFU accuracy and byte image independently tested.',
})
(OUT/'build_receipt.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({k:v for k,v in receipt.items() if k not in ['steps','baseline_13_modes_unchanged_sha256']}, indent=2))
