#!/usr/bin/env python3
import json, pathlib as P, subprocess as S

root = P.Path(__file__).resolve().parent
exe = str(root / "measure_phys_io")
so = str(root / "spill_engine.so")
spill = str(root / ".tmp_verify_spill.bin")

modes = ["ram_materialized", "disk_buffered_no_evict", "disk_fadvise_cold", "disk_odirect_fused", "disk_odirect_unfused_3x"]
ref_in = ref_out = None
for mode in modes:
    d = json.loads(S.check_output([exe, so, mode, spill, "sdb", "1"]).decode().strip())
    if ref_in is None:
        ref_in, ref_out = d["input_chk"], d["output_chk"]
    else:
        assert d["input_chk"] == ref_in, f"input mismatch on {mode}"
        assert d["output_chk"] == ref_out, f"output mismatch on {mode}"
    if mode == "disk_odirect_fused":
        assert d["pagecache_after_write_mib"] == 0.0
        assert d["pagecache_after_read_mib"] == 0.0
        assert d["proc_read_bytes_mib"] >= 32.0
        assert d["proc_write_bytes_mib"] >= 32.0
    if mode == "disk_buffered_no_evict":
        assert d["pagecache_after_write_mib"] >= 32.0
assert not P.Path(spill).exists()
print("ALL_VERIFY_PHYS_IO_PASS", ref_in, ref_out)
