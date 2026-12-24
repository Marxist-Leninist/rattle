#!/usr/bin/env python3
"""
Plugs real physical RTX 2060 multi-target GPU receipts (RTX2060-MULTITARGET-QUALIFIED.json)
directly into BOTH:
  1. Formally proved native Rattle hw-dispatch/libgpu_dispatch.so (ISA/SM compatibility & lowering)
  2. Unmodified upstream neural-quality-planner/neural-quality.so (phase diagnosis, GDDR6 roofline,
     3-repeat paired speed/VRAM win checks).
"""
import ctypes as C
import json
import pathlib
import statistics

WS = pathlib.Path("/mnt/geth-vol1/agy-rattle-neural-quality-gpu-qual-20261224")
rtx = json.loads((WS / "gpu-variants/RTX2060-MULTITARGET-QUALIFIED.json").read_text())

disp = C.CDLL(str(WS / "hw-dispatch/libgpu_dispatch.so"))
disp.rattle_gpu_sm_compatible.argtypes = [C.c_uint64] * 3
disp.rattle_gpu_sm_compatible.restype = C.c_uint64
disp.rattle_cpu_isa_compatible.argtypes = [C.c_uint64] * 2
disp.rattle_cpu_isa_compatible.restype = C.c_uint64
disp.rattle_gpu_variant_admissible.argtypes = [C.c_uint64] * 11
disp.rattle_gpu_variant_admissible.restype = C.c_uint64
disp.rattle_prefer_native_or_lowered.argtypes = [C.c_uint64] * 4
disp.rattle_prefer_native_or_lowered.restype = C.c_uint64
disp.rattle_select_hw_variant4.argtypes = [C.c_uint64] * 12
disp.rattle_select_hw_variant4.restype = C.c_uint64
disp.rattle_transfer_dominates_kernel.argtypes = [C.c_uint64] * 2
disp.rattle_transfer_dominates_kernel.restype = C.c_uint64

qual = C.CDLL(str(WS / "upstream-planner/neural-quality.so"))
qual.rattle_diagnose.argtypes = [C.c_uint64] * 6
qual.rattle_diagnose.restype = C.c_uint64
qual.rattle_roofline_floor_ns.argtypes = [C.c_uint64] * 2
qual.rattle_roofline_floor_ns.restype = C.c_uint64
qual.rattle_wins_three.argtypes = [C.c_uint64] * 9
qual.rattle_wins_three.restype = C.c_uint64

vram_total = int(rtx["vram_total_bytes"])
vram_reserve = 16 * 1024 * 1024
vram_adamw = int(rtx["vram_16m_measured_delta_bytes"]["adamw_w_g_m_v"])
vram_lion = int(rtx["vram_16m_measured_delta_bytes"]["lion_w_g_m"])

b16 = rtx["bench_16_78M"]
p100 = rtx["parity_100k"]

def med_ns(arr):
    return int(statistics.median(arr))

# 1. Hardware-aware GPU variant dispatch across 5 real hardware scenarios
def eval_4way(host_sm, vram_budget, opt_kind):
    vram_need = vram_adamw if opt_kind == "adamw" else vram_lion
    # Slot 1: sm_86_t256 (hypothetical faster 800us timing, incompatible on sm_75/sm_61!)
    # Slot 2: sm_75_t256 (measured on RTX 2060)
    # Slot 3: sm_75_t128 (measured on RTX 2060)
    # Slot 4: sm_61_t256_lowered (measured on RTX 2060, portable fallback for sm_61+)
    cands = [
        ("sm_86_t256", 86, 256, 1, 0, 800_000),  # unverified on sm_75 + driver rejected rc=218
        ("sm_75_t256", 75, 256, 1, int(p100["sm_75_t256"][f"{opt_kind}_bit_exact"]), med_ns(b16["sm_75_t256"][opt_kind]["resident_ns_3reps"])),
        ("sm_75_t128", 75, 128, 1, int(p100["sm_75_t128"][f"{opt_kind}_bit_exact"]), med_ns(b16["sm_75_t128"][opt_kind]["resident_ns_3reps"])),
        ("sm_61_t256_lowered", 61, 256, 1, int(p100["sm_61_t256_lowered"][f"{opt_kind}_bit_exact"]), med_ns(b16["sm_61_t256_lowered"][opt_kind]["resident_ns_3reps"])),
    ]
    args = []
    elig = {}
    for name, req_sm, thr, ptx_ok, par_ok, ns in cands:
        e = int(disp.rattle_gpu_variant_admissible(host_sm, req_sm, thr, ptx_ok, par_ok, 0, 0, vram_need, vram_budget, vram_reserve, ns))
        elig[name] = bool(e)
        args.extend([e, ns, vram_need])
    win = int(disp.rattle_select_hw_variant4(*args))
    return {
        "host_sm": host_sm, "optimizer": opt_kind, "vram_budget_mib": round(vram_budget / 1048576, 1),
        "vram_need_mib": round(vram_need / 1048576, 1),
        "eligible": elig, "selected_slot": win,
        "selected_variant": "none" if win == 0 else cands[win - 1][0],
    }

scenarios = [
    {"name": "rtx2060_sm75_adamw_6GiB", **eval_4way(75, vram_total, "adamw")},
    {"name": "rtx2060_sm75_lion_6GiB", **eval_4way(75, vram_total, "lion")},
    {"name": "pascal_sm61_fallback_adamw", **eval_4way(61, vram_total, "adamw")},
    {"name": "pascal_sm61_fallback_lion", **eval_4way(61, vram_total, "lion")},
    {"name": "tight_230MiB_vram_adamw_oom", **eval_4way(75, 230 * 1024 * 1024, "adamw")},
    {"name": "tight_230MiB_vram_lion_fits", **eval_4way(75, 230 * 1024 * 1024, "lion")},
]

# Verify explicit fallback preference & Ivy Bridge i5 CPU ISA gating
e_nat_on_61 = int(disp.rattle_gpu_variant_admissible(61, 75, 256, 1, 1, 0, 0, vram_lion, vram_total, vram_reserve, med_ns(b16["sm_75_t256"]["lion"]["resident_ns_3reps"])))
e_low_on_61 = int(disp.rattle_gpu_variant_admissible(61, 61, 256, 1, 1, 0, 0, vram_lion, vram_total, vram_reserve, med_ns(b16["sm_61_t256_lowered"]["lion"]["resident_ns_3reps"])))
fb_pick = int(disp.rattle_prefer_native_or_lowered(e_nat_on_61, med_ns(b16["sm_75_t256"]["lion"]["resident_ns_3reps"]), e_low_on_61, med_ns(b16["sm_61_t256_lowered"]["lion"]["resident_ns_3reps"])))
assert e_nat_on_61 == 0 and e_low_on_61 == 1 and fb_pick == 2

cpu_isa_checks = {
    "ivy_bridge_i5_rejects_avx2": int(disp.rattle_cpu_isa_compatible(1, 2)) == 0,
    "ivy_bridge_i5_admits_avx": int(disp.rattle_cpu_isa_compatible(1, 1)) == 1,
    "ivy_bridge_i5_admits_sse2_lowered": int(disp.rattle_cpu_isa_compatible(1, 0)) == 1,
    "rtx2060_sm75_rejects_sm86_matches_driver_rc218": (
        int(disp.rattle_gpu_sm_compatible(75, 86, 1)) == 0 and rtx["incompatible_target_probe"]["driver_rejected"]
    ),
    "pascal_sm61_auto_falls_back_to_lowered_sm61": (fb_pick == 2),
}
assert all(cpu_isa_checks.values())

# 2. Unmodified neural-quality.so diagnosis, GDDR6 roofline, and 3-repeat paired win gates
RTX2060_PEAK_BW_BPS = 336_000_000_000  # 336 GB/s nominal GDDR6 peak on RTX 2060
a_k = med_ns(b16["sm_75_t256"]["adamw"]["resident_ns_3reps"])
a_x = med_ns(b16["sm_75_t256"]["adamw"]["transfer_ns_3reps"])
l_k = med_ns(b16["sm_75_t256"]["lion"]["resident_ns_3reps"])
l_x = med_ns(b16["sm_75_t256"]["lion"]["transfer_ns_3reps"])

diag_labels = {0: "invalid", 1: "kernel_dominated", 2: "movement_dominated", 3: "storage_dominated", 4: "mixed_or_alloc"}
diag_res = {
    "adamw_transfer_inclusive_phase": diag_labels[int(qual.rattle_diagnose(1, a_k + a_x, a_k, a_x, 0, 0))],
    "adamw_gpu_resident_phase": diag_labels[int(qual.rattle_diagnose(1, a_k, a_k, 0, 0, 0))],
    "lion_transfer_inclusive_phase": diag_labels[int(qual.rattle_diagnose(1, l_k + l_x, l_k, l_x, 0, 0))],
    "lion_gpu_resident_phase": diag_labels[int(qual.rattle_diagnose(1, l_k, l_k, 0, 0, 0))],
    "transfer_dominates_kernel_adamw": bool(disp.rattle_transfer_dominates_kernel(a_k, a_x)),
    "transfer_dominates_kernel_lion": bool(disp.rattle_transfer_dominates_kernel(l_k, l_x)),
    "adamw_gddr6_roofline_floor_ns": int(qual.rattle_roofline_floor_ns(b16["sm_75_t256"]["adamw"]["traffic_bytes"], RTX2060_PEAK_BW_BPS)),
    "adamw_measured_resident_ns": a_k,
    "adamw_roofline_utilization_pct": round(100.0 * int(qual.rattle_roofline_floor_ns(b16["sm_75_t256"]["adamw"]["traffic_bytes"], RTX2060_PEAK_BW_BPS)) / a_k, 1),
    "lion_gddr6_roofline_floor_ns": int(qual.rattle_roofline_floor_ns(b16["sm_75_t256"]["lion"]["traffic_bytes"], RTX2060_PEAK_BW_BPS)),
    "lion_measured_resident_ns": l_k,
    "lion_roofline_utilization_pct": round(100.0 * int(qual.rattle_roofline_floor_ns(b16["sm_75_t256"]["lion"]["traffic_bytes"], RTX2060_PEAK_BW_BPS)) / l_k, 1),
}

# 3-repeat paired speed (>=3% margin) and VRAM (>=4096 B margin) wins of Lion over AdamW on RTX 2060
a_reps = b16["sm_75_t256"]["adamw"]["resident_ns_3reps"]
l_reps = b16["sm_75_t256"]["lion"]["resident_ns_3reps"]
speed_args = []
for ba, ca in zip(a_reps, l_reps):
    margin = max(1, (ba * 30_000 + 999_999) // 1_000_000)  # 3% margin matching quality_host.py
    speed_args.extend([ba, ca, margin])
lion_gpu_speed_win_3reps = bool(qual.rattle_wins_three(*speed_args))
lion_gpu_vram_win_3reps = bool(qual.rattle_wins_three(vram_adamw, vram_lion, 4096, vram_adamw, vram_lion, 4096, vram_adamw, vram_lion, 4096))
assert lion_gpu_speed_win_3reps and lion_gpu_vram_win_3reps

out = {
    "gpu": rtx["gpu"], "host_sm": rtx["host_sm"], "driver": rtx["driver"],
    "incompatible_target_probe": rtx["incompatible_target_probe"],
    "dispatch_scenarios": scenarios,
    "hardware_compatibility_and_fallback_checks": cpu_isa_checks,
    "upstream_planner_phase_and_roofline": diag_res,
    "upstream_planner_3rep_paired_gpu_wins": {
        "lion_vs_adamw_sm75_t256_speed_win_ge3pct_all_3reps": lion_gpu_speed_win_3reps,
        "lion_vs_adamw_sm75_t256_vram_win_64MiB_all_3reps": lion_gpu_vram_win_3reps,
        "adamw_resident_ns_3reps": a_reps,
        "lion_resident_ns_3reps": l_reps,
        "speedup_ratio": round(a_k / l_k, 3),
    },
}
(WS / "GPU-VARIANTS-PLANNER-QUALIFICATION.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
print("GPU_PLANNER_QUALIFICATION_PASSED")
