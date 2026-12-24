#!/usr/bin/env python3
"""
Live hardware-aware calibration, PTRACE dynamic instruction-class profiling,
and Rattle bottleneck classification / kernel selection driver.

Calls the actual compiled native Rattle DSO (`librattle_hw_selector.so`)
on real physical O_DIRECT I/O and hot-cache/DRAM packed-sign4 compute runs.
"""
import ctypes
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
u64 = ctypes.c_uint64


def load_rattle_dso(path: Path):
    lib = ctypes.CDLL(str(path))
    sigs = {
        "rattle_hw_profile_matches": [u64] * 4,
        "rattle_io_plan_fits": [u64] * 6,
        "rattle_select_io_plan_4": [u64] * 22,
        "rattle_classify_bottleneck": [u64] * 8,
        "rattle_select_compute_kernel_4": [u64] * 20,
        "rattle_recommend_action": [u64] * 3,
    }
    for name, argtypes in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = u64
    return lib


def fnv1a_64(text: str) -> int:
    h = 0xCBF29CE484222325
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def probe_hardware(workdir: Path) -> dict:
    mem_total_kib = 0
    mem_avail_kib = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                mem_total_kib = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail_kib = int(line.split()[1])

    flags = set()
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].strip().split())
                break
    isa_tier = [f for f in ("sse4_2", "avx", "avx2", "fma", "bmi2", "avx512f", "avx512bw", "avx512vl") if f in flags]

    stv = os.statvfs(str(workdir))
    align_bytes = int(stv.f_bsize)
    cpu_count = os.cpu_count() or 1
    arch = platform.machine()
    sig_str = f"arch={arch}|cpus={cpu_count}|isa={','.join(isa_tier)}|align={align_bytes}"
    hw_hash = fnv1a_64(sig_str)
    return {
        "arch": arch,
        "cpu_count": cpu_count,
        "isa_flags": isa_tier,
        "storage_align_bytes": align_bytes,
        "mem_total_kib": mem_total_kib,
        "mem_avail_kib": mem_avail_kib,
        "profile_signature": sig_str,
        "hw_hash": hw_hash,
    }


def deterministic_packed_bytes(n: int) -> bytes:
    buf = bytearray(n)
    s = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1
    for i in range(min(256, n)):
        buf[i] = i
    for i in range(256, n):
        s = (s ^ (s >> 12)) & mask
        s = (s ^ ((s << 25) & mask)) & mask
        s = (s ^ (s >> 27)) & mask
        buf[i] = ((s * 2685821657736338717) & mask) >> 56
    return bytes(buf)


def expected_bf16_sha256(packed: bytes) -> str:
    lut = [b""] * 256
    for b in range(256):
        lo = 0x3F80 if (b & 0x0F) >= 8 else 0xBF80
        hi = 0x3F80 if ((b >> 4) & 0x0F) >= 8 else 0xBF80
        lut[b] = lo.to_bytes(2, "little") + hi.to_bytes(2, "little")
    h = hashlib.sha256()
    chunk = 65536
    for i in range(0, len(packed), chunk):
        h.update(b"".join(lut[b] for b in packed[i : i + chunk]))
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_dso_ffi_boundaries(lib) -> dict:
    # Verify exact boundary guards, sentinel 999 rejection, and instruction-count tie breaking
    assert lib.rattle_hw_profile_matches(42, 42, 4096, 4096) == 1
    assert lib.rattle_hw_profile_matches(42, 43, 4096, 4096) == 0
    assert lib.rattle_hw_profile_matches(42, 42, 4096, 0) == 0
    assert lib.rattle_io_plan_fits(1 << 50, 0, 4096, 4096, 100, 1) == 999  # out-of-range sentinel
    assert lib.rattle_io_plan_fits(10000, 2000, 4096, 4097, 100, 1) == 0   # unaligned block rejected
    assert lib.rattle_io_plan_fits(10000, 2000, 4096, 4096, 8001, 1) == 0  # reserve margin enforced
    assert lib.rattle_io_plan_fits(10000, 2000, 4096, 4096, 8000, 1) == 1  # exact reserve boundary ok
    assert lib.rattle_io_plan_fits(10000, 2000, 4096, 4096, 8000, 0) == 0  # unverified rejected
    assert lib.rattle_classify_bottleneck(0, 0, 0, 0, 0, 0, 0, 0) == 0     # zero invalid
    assert lib.rattle_classify_bottleneck(1 << 50, 0, 0, 0, 0, 0, 0, 0) == 999  # sentinel
    # Tie-break test: equal wall time (500 us), candidate 3 has fewer dynamic instructions (2000 < 5000)
    tie_win = lib.rattle_select_compute_kernel_4(
        77, 77, 100000, 10000,
        500, 5000, 1000, 1,
        500, 4000, 1000, 1,
        500, 2000, 1000, 1,
        400, 1000, 1000, 0,  # faster but exact=0 -> must be rejected
    )
    assert tie_win == 3, f"expected tie-break winner 3, got {tie_win}"
    assert lib.rattle_recommend_action(1, 2, 3) == 12
    assert lib.rattle_recommend_action(1, 0, 3) == 0
    assert lib.rattle_recommend_action(3, 1, 0) == 0
    assert lib.rattle_recommend_action(9, 1, 1) == 999
    return {"passed": True, "checks": 15}


def run_io_calibration(workdir: Path, reps: int = 3) -> dict:
    in_bytes = 4 * 1024 * 1024
    in_path = workdir / "cal_input_4mib.bin"
    out_path = workdir / "cal_output_16mib.bin"
    packed = deterministic_packed_bytes(in_bytes)
    in_path.write_bytes(packed)
    exp_sha = expected_bf16_sha256(packed)

    arms = [
        ("full_4mib", "full", 4194304),
        ("chunk_1mib", "chunk", 1048576),
        ("doublebuf_256kib", "doublebuf", 262144),
        ("chunk_256kib", "chunk", 262144),
        ("chunk_64kib", "chunk", 65536),
    ]
    raw_runs = []
    for rep in range(reps):
        order = arms[rep % len(arms) :] + arms[: rep % len(arms)]
        for name, mode, blk in order:
            if out_path.exists():
                out_path.unlink()
            res = subprocess.run(
                [str(ROOT / "io_calibrate"), mode, str(blk), str(in_path), str(out_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            rec = json.loads(res.stdout.strip())
            got_sha = sha256_file(out_path)
            rec["name"] = name
            rec["rep"] = rep
            rec["exact"] = 1 if got_sha == exp_sha else 0
            assert rec["exact"] == 1, f"I/O parity failed for {name} rep={rep}"
            raw_runs.append(rec)

    if out_path.exists():
        out_path.unlink()
    if in_path.exists():
        in_path.unlink()

    summary = {}
    for name, mode, blk in arms:
        rows = [r for r in raw_runs if r["name"] == name]
        summary[name] = {
            "mode": mode,
            "block_bytes": blk,
            "reps": len(rows),
            "all_exact": all(r["exact"] == 1 for r in rows),
            "median_wall_us": int(statistics.median(r["wall_us"] for r in rows)),
            "median_read_us": int(statistics.median(r["read_us"] for r in rows)),
            "median_compute_us": int(statistics.median(r["compute_us"] for r in rows)),
            "median_write_us": int(statistics.median(r["write_us"] for r in rows)),
            "median_sync_us": int(statistics.median(r["sync_us"] for r in rows)),
            "read_calls": rows[0]["read_calls"],
            "write_calls": rows[0]["write_calls"],
            "median_vmhwm_kib": int(statistics.median(r["vmhwm_kib"] for r in rows)),
            "median_io_read_bytes": int(statistics.median(r["io_read_bytes"] for r in rows)),
            "median_io_write_bytes": int(statistics.median(r["io_write_bytes"] for r in rows)),
        }
    return {"expected_bf16_sha256": exp_sha, "summary": summary, "raw_runs": raw_runs}


def parse_objdump_and_symbols(exe: Path):
    nm_out = subprocess.check_output(["nm", "-nS", str(exe)], text=True)
    syms = {}
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[2] in ("T", "t"):
            start = int(parts[0], 16)
            size = int(parts[1], 16)
            syms[parts[3]] = (start, start + size)

    od_out = subprocess.check_output(["objdump", "-d", str(exe)], text=True)
    disasm = {}
    ins_re = re.compile(r"^\s*([0-9a-f]+):\s+(?:[0-9a-f]{2}\s+)+([a-z0-9_.]+)\s*(.*)$")
    for line in od_out.splitlines():
        m = ins_re.match(line)
        if m:
            addr = int(m.group(1), 16)
            mnem = m.group(2)
            ops = m.group(3).split("#")[0].strip()
            disasm[addr] = (mnem, ops)
    return syms, disasm


def classify_x86_instruction(mnem: str, ops: str) -> str:
    if mnem.startswith("j") or mnem in ("call", "callq", "ret", "retq", "loop", "loope", "loopne"):
        return "branch"
    if "(" in ops and not mnem.startswith("lea"):
        return "mem"
    return "alu"


def trace_kernel_instructions(exe: Path, syms: dict, disasm: dict, fmt: str, kid: int, sym_name: str, n_bytes: int = 4096) -> dict:
    res = subprocess.run(
        [str(ROOT / "inst_tracer"), str(exe), fmt, str(kid), str(n_bytes), "1", "1"],
        check=True,
        capture_output=True,
        text=True,
    )
    lo, hi = syms[sym_name]
    alu = mem = branch = simd = total_in_sym = total_bracket = 0
    for line in res.stdout.splitlines():
        if line.startswith("TOTAL_DYNAMIC_INSTS "):
            total_bracket = int(line.split()[1])
        elif line.startswith("PC "):
            _, pc_hex, cnt_s = line.split()
            pc = int(pc_hex, 16)
            cnt = int(cnt_s)
            if lo <= pc < hi:
                total_in_sym += cnt
                mnem, ops = disasm.get(pc, ("unknown", ""))
                cls = classify_x86_instruction(mnem, ops)
                if cls == "branch":
                    branch += cnt
                elif cls == "mem":
                    mem += cnt
                else:
                    alu += cnt
                if mnem.startswith(("v", "p")) and mnem not in ("push", "pop", "pushq", "popq"):
                    simd += cnt
    assert alu + mem + branch == total_in_sym
    return {
        "symbol": sym_name,
        "n_bytes": n_bytes,
        "total_bracket_insts": total_bracket,
        "kernel_total_insts": total_in_sym,
        "alu_insts": alu,
        "mem_insts": mem,
        "branch_insts": branch,
        "simd_insts": simd,
        "branch_pct": round(100.0 * branch / max(1, total_in_sym), 2),
        "simd_pct": round(100.0 * simd / max(1, total_in_sym), 2),
    }


def run_compute_calibration(reps: int = 5) -> dict:
    exe = ROOT / "compute_bench"
    syms, disasm = parse_objdump_and_symbols(exe)
    kernels = [
        (1, "k1_branchy"),
        (2, "k2_branchless"),
        (3, "k3_avx2"),
        (4, "k4_avx512"),
        (5, "k5_broken"),
    ]
    results = {}
    for fmt in ("f32", "bf16"):
        fmt_res = {"hot_cache_4k_x4000": {}, "dram_4mib_x5": {}, "ptrace_4096": {}}
        for kid, kname in kernels:
            fmt_res["ptrace_4096"][kname] = trace_kernel_instructions(exe, syms, disasm, fmt, kid, f"{kname}_{fmt}", 4096)

        raw_hot = {kname: [] for _, kname in kernels}
        for rep in range(reps):
            order = kernels[rep % len(kernels) :] + kernels[: rep % len(kernels)]
            for kid, kname in order:
                res = subprocess.run([str(exe), fmt, str(kid), "4096", "4000", "0"], check=True, capture_output=True, text=True)
                raw_hot[kname].append(json.loads(res.stdout.strip()))
        for kid, kname in kernels:
            rows = raw_hot[kname]
            fmt_res["hot_cache_4k_x4000"][kname] = {
                "kid": kid,
                "exact": 1 if all(r["exact"] == 1 for r in rows) else 0,
                "median_elapsed_us": int(statistics.median(r["elapsed_us"] for r in rows)),
                "min_elapsed_us": int(min(r["elapsed_us"] for r in rows)),
                "median_vmhwm_kib": int(statistics.median(r["vmhwm_kib"] for r in rows)),
                "iters": 4000,
                "n_bytes": 4096,
                "out_bytes": rows[0]["out_bytes"],
            }

        raw_dram = {kname: [] for _, kname in kernels}
        for rep in range(3):
            order = kernels[rep % len(kernels) :] + kernels[: rep % len(kernels)]
            for kid, kname in order:
                res = subprocess.run([str(exe), fmt, str(kid), "4194304", "5", "0"], check=True, capture_output=True, text=True)
                raw_dram[kname].append(json.loads(res.stdout.strip()))
        for kid, kname in kernels:
            rows = raw_dram[kname]
            med_5 = int(statistics.median(r["elapsed_us"] for r in rows))
            fmt_res["dram_4mib_x5"][kname] = {
                "kid": kid,
                "exact": 1 if all(r["exact"] == 1 for r in rows) else 0,
                "median_5iter_us": med_5,
                "per_pass_ms": round((med_5 / 5.0) / 1000.0, 3),
                "median_vmhwm_kib": int(statistics.median(r["vmhwm_kib"] for r in rows)),
                "n_bytes": 4194304,
                "out_bytes": rows[0]["out_bytes"],
            }
        results[fmt] = fmt_res
    return results


def main():
    lib = load_rattle_dso(ROOT / "librattle_hw_selector.so")
    ffi_checks = verify_dso_ffi_boundaries(lib)
    hw = probe_hardware(ROOT)
    io_cal = run_io_calibration(ROOT, reps=3)
    comp_cal = run_compute_calibration(reps=5)

    PHASE_NAMES = {
        0: "INVALID_ZERO",
        1: "STORAGE_IO_BOUND",
        2: "MEMORY_BANDWIDTH_BOUND",
        3: "COMPUTE_BRANCH_BOUND",
        4: "COMPUTE_ALU_SIMD_GPU_BOUND",
    }
    IO_NAMES = {
        0: "RECALIBRATE_REQUIRED",
        1: "full_4mib",
        2: "chunk_1mib",
        3: "doublebuf_256kib",
        4: "chunk_64kib",
        5: "NONE_FIT",
    }
    KERN_NAMES = {
        0: "RECALIBRATE_REQUIRED",
        1: "k1_branchy",
        2: "k2_branchless",
        3: "k3_avx2",
        4: "k4_avx512",
        5: "NONE_VERIFIED_FIT",
    }

    s_io = io_cal["summary"]
    io_cands = [s_io["full_4mib"], s_io["chunk_1mib"], s_io["doublebuf_256kib"], s_io["chunk_64kib"]]
    hw_hash = hw["hw_hash"]
    align = hw["storage_align_bytes"]

    def call_select_io(cur_hash, cur_align, avail_kib, reserve_kib):
        args = [hw_hash, cur_hash, align, cur_align, avail_kib, reserve_kib]
        for c in io_cands:
            args.extend([c["block_bytes"], c["median_vmhwm_kib"], c["median_wall_us"], 1 if c["all_exact"] else 0])
        return int(lib.rattle_select_io_plan_4(*args))

    io_phase_decisions = {}
    for name in ("full_4mib", "chunk_1mib", "doublebuf_256kib", "chunk_256kib", "chunk_64kib"):
        c = s_io[name]
        io_us = c["median_read_us"] + c["median_write_us"] + c["median_sync_us"]
        phase = int(lib.rattle_classify_bottleneck(c["median_compute_us"], 0, io_us, 0, 0, 0, 0, 0))
        assert phase == 1
        io_phase_decisions[name] = {
            "compute_us": c["median_compute_us"],
            "io_plus_sync_us": io_us,
            "phase_code": phase,
            "phase_name": PHASE_NAMES[phase],
        }

    # Cover all 6 outcomes: full_4mib -> chunk_1mib -> doublebuf_256kib -> chunk_64kib -> NONE_FIT -> RECALIBRATE
    io_scenarios = []
    scenario_specs = [
        ("live_host_ample_ram", hw_hash, align, hw["mem_avail_kib"], 2 * 1024 * 1024),
        ("tight_ram_8mib_usable", hw_hash, align, 16384, 8192),
        ("constrained_ram_4_5mib_usable", hw_hash, align, 12800, 8192),
        ("severe_ram_2_5mib_usable", hw_hash, align, 10752, 8192),
        ("extreme_ram_1mib_usable_oom_guard", hw_hash, align, 9216, 8192),
        ("hardware_changed_hash_mismatch", hw_hash ^ 1, align, hw["mem_avail_kib"], 2 * 1024 * 1024),
        ("storage_alignment_changed_64k", hw_hash, 65536, hw["mem_avail_kib"], 2 * 1024 * 1024),
    ]
    for sname, ch, ca, av, resv in scenario_specs:
        sel = call_select_io(ch, ca, av, resv)
        act = int(lib.rattle_recommend_action(1, sel, 4 if sel != 0 else 0))
        io_scenarios.append({
            "scenario": sname,
            "avail_kib": av,
            "reserve_kib": resv,
            "usable_kib": max(0, av - resv),
            "cur_align_bytes": ca,
            "hw_hash_match": (ch == hw_hash),
            "selected_code": sel,
            "selected_plan": IO_NAMES[sel],
            "recommended_action_code": act,
        })

    compute_decisions = {}
    for fmt in ("f32", "bf16"):
        hot = comp_cal[fmt]["hot_cache_4k_x4000"]
        dram = comp_cal[fmt]["dram_4mib_x5"]
        tr = comp_cal[fmt]["ptrace_4096"]

        t1 = tr["k1_branchy"]
        p_branchy = int(lib.rattle_classify_bottleneck(
            hot["k1_branchy"]["median_elapsed_us"], 0, 0,
            t1["alu_insts"], t1["mem_insts"], t1["branch_insts"],
            4096 + hot["k1_branchy"]["out_bytes"], 100
        ))
        t2 = tr["k2_branchless"]
        p_branchless = int(lib.rattle_classify_bottleneck(
            hot["k2_branchless"]["median_elapsed_us"], 0, 0,
            t2["alu_insts"], t2["mem_insts"], t2["branch_insts"],
            4096 + hot["k2_branchless"]["out_bytes"], 100
        ))
        t4 = tr["k4_avx512"]
        p_dram_roofline = int(lib.rattle_classify_bottleneck(
            dram["k4_avx512"]["median_5iter_us"], 0, 0,
            t4["alu_insts"], t4["mem_insts"], t4["branch_insts"],
            4096 + hot["k4_avx512"]["out_bytes"], 2000
        ))

        # Hot-cache selection
        args_hot = [hw_hash, hw_hash, hw["mem_avail_kib"], 2 * 1024 * 1024]
        for kn in ("k1_branchy", "k2_branchless", "k3_avx2", "k4_avx512"):
            args_hot.extend([hot[kn]["median_elapsed_us"], tr[kn]["kernel_total_insts"], hot[kn]["median_vmhwm_kib"], hot[kn]["exact"]])
        win_hot = int(lib.rattle_select_compute_kernel_4(*args_hot))

        # DRAM-streaming selection (full 4 MiB tensor)
        args_dram = [hw_hash, hw_hash, hw["mem_avail_kib"], 2 * 1024 * 1024]
        for kn in ("k1_branchy", "k2_branchless", "k3_avx2", "k4_avx512"):
            args_dram.extend([dram[kn]["median_5iter_us"], tr[kn]["kernel_total_insts"], dram[kn]["median_vmhwm_kib"], dram[kn]["exact"]])
        win_dram = int(lib.rattle_select_compute_kernel_4(*args_dram))

        # Adversarial fast-but-broken test (slot 4 = k5_broken with exact=0)
        args_adv = [hw_hash, hw_hash, hw["mem_avail_kib"], 2 * 1024 * 1024]
        for kn in ("k1_branchy", "k2_branchless", "k3_avx2", "k5_broken"):
            args_adv.extend([hot[kn]["median_elapsed_us"], tr[kn]["kernel_total_insts"], hot[kn]["median_vmhwm_kib"], hot[kn]["exact"]])
        win_adv = int(lib.rattle_select_compute_kernel_4(*args_adv))
        assert win_adv != 4

        compute_decisions[fmt] = {
            "k1_branchy_phase": PHASE_NAMES[p_branchy],
            "k1_branchy_branch_pct": t1["branch_pct"],
            "k2_branchless_phase": PHASE_NAMES[p_branchless],
            "k2_branchless_branch_pct": t2["branch_pct"],
            "dram_roofline_phase": PHASE_NAMES[p_dram_roofline],
            "hot_cache_selected_code": win_hot,
            "hot_cache_selected_kernel": KERN_NAMES[win_hot],
            "dram_4mib_selected_code": win_dram,
            "dram_4mib_selected_kernel": KERN_NAMES[win_dram],
            "recommended_action_from_branchy": int(lib.rattle_recommend_action(p_branchy, 1, win_hot)),
            "recommended_action_from_branchless": int(lib.rattle_recommend_action(p_branchless, 1, win_hot)),
            "recommended_action_dram_streaming": int(lib.rattle_recommend_action(p_dram_roofline, 1, win_dram)),
            "adversarial_k5_broken_wall_us": hot["k5_broken"]["median_elapsed_us"],
            "adversarial_k5_broken_exact": hot["k5_broken"]["exact"],
            "adversarial_selected_kernel": KERN_NAMES[win_adv],
            "adversarial_rejected_broken": (win_adv != 4),
        }

    # Exact published RTX 2060 160-step dyadic training telemetry from experiments/gpu-ptx-dyadic-training-sm75-20261224
    rtx_hash = fnv1a_64("arch=x86_64|gpu=sm_75_6gb|profile=published_dyadic_160step")
    rtx_cpu_us = 12059906   # train_sec=12.0599055, peakRSSKiB=39124
    rtx_hyb_us = 13526707   # train_sec=13.5267071, peakRSSKiB=146924, HtoD+DtoH=588,226,560 bytes
    rtx_gpu_us = 827344     # train_sec=0.8273441,  peakRSSKiB=137048, HtoD+DtoH=1,412,960 bytes
    rtx_cpu_kib, rtx_hyb_kib, rtx_gpu_kib = 39124, 146924, 137048

    sel_rtx = int(lib.rattle_select_compute_kernel_4(
        rtx_hash, rtx_hash, 8852596, 2097152,
        rtx_cpu_us, 1, rtx_cpu_kib, 1,
        rtx_hyb_us, 1, rtx_hyb_kib, 1,
        rtx_gpu_us, 1, rtx_gpu_kib, 1,
        0, 0, 0, 0,
    ))
    sel_cross_stale = int(lib.rattle_select_compute_kernel_4(
        rtx_hash, hw_hash, hw["mem_avail_kib"], 2097152,
        rtx_cpu_us, 1, rtx_cpu_kib, 1,
        rtx_hyb_us, 1, rtx_hyb_kib, 1,
        rtx_gpu_us, 1, rtx_gpu_kib, 1,
        0, 0, 0, 0,
    ))
    sel_cpu_only = int(lib.rattle_select_compute_kernel_4(
        hw_hash, hw_hash, hw["mem_avail_kib"], 2097152,
        rtx_cpu_us, 1, rtx_cpu_kib, 1,
        rtx_hyb_us, 1, rtx_hyb_kib, 0,
        rtx_gpu_us, 1, rtx_gpu_kib, 0,
        0, 0, 0, 0,
    ))
    RTX_NAMES = {0: "RECALIBRATE_REQUIRED", 1: "cpu_only", 2: "hybrid_cpu_gpu", 3: "gpu_only_rattle_ptx"}
    assert sel_rtx == 3 and sel_cross_stale == 0 and sel_cpu_only == 1

    measured = {
        "hardware_probe": hw,
        "dso_sha256": sha256_file(ROOT / "librattle_hw_selector.so"),
        "ffi_boundary_checks": ffi_checks,
        "io_calibration_live": {
            "expected_bf16_sha256": io_cal["expected_bf16_sha256"],
            "summary": io_cal["summary"],
            "phase_classifications": io_phase_decisions,
            "rattle_dso_scenarios": io_scenarios,
        },
        "compute_calibration_live": {
            "benchmarks": comp_cal,
            "rattle_dso_decisions": compute_decisions,
        },
        "cross_hardware_ingested_rtx2060_receipt": {
            "source_branch": "experiments/gpu-ptx-dyadic-training-sm75-20261224",
            "source_file": "rattle/experiments/gpu-ptx-backend/integration/fulltrain/receipts/matched_results.json",
            "note": "Ingested from published 160-step dyadic training receipt (not re-executed on GPU in this CPU-host run).",
            "ingested_us": {"cpu_only": rtx_cpu_us, "hybrid": rtx_hyb_us, "gpu_only": rtx_gpu_us},
            "ingested_peak_kib": {"cpu_only": rtx_cpu_kib, "hybrid": rtx_hyb_kib, "gpu_only": rtx_gpu_kib},
            "ingested_pcie_bytes": {"hybrid": 588226560, "gpu_only": 1412960},
            "rtx2060_profile_selected": RTX_NAMES[sel_rtx],
            "cross_machine_reuse_result": RTX_NAMES[sel_cross_stale],
            "recalibrated_cpu_only_selected": RTX_NAMES[sel_cpu_only],
        },
    }
    (ROOT / "MEASURED.json").write_text(json.dumps(measured, indent=2) + "\n")
    print("CALIBRATION_SUITE_COMPLETE")
    print(json.dumps({
        "io_scenarios": [(x["scenario"], x["usable_kib"], x["selected_plan"], x["recommended_action_code"]) for x in io_scenarios],
        "compute_decisions": compute_decisions,
        "cross_hardware": measured["cross_hardware_ingested_rtx2060_receipt"],
    }, indent=2))


if __name__ == "__main__":
    main()
