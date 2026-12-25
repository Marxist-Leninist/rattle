"""Pure-Python / Torch deterministic .safetensors exporter with SHA-256 manifest.
Converts our trained .pt checkpoints (K=16 and K=32) into safe, zero-pickle .safetensors
files and verifies exact round-trip tensor equality.
"""
import hashlib
import json
import pathlib
import struct
import sys
import torch


def save_safetensors_pure(state_dict: dict, out_path: pathlib.Path, metadata: dict | None = None):
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs = []
    offset = 0
    for name in sorted(state_dict.keys()):
        t = state_dict[name].detach().cpu().contiguous()
        if t.dtype == torch.float32:
            dt = "F32"
        elif t.dtype == torch.bool:
            dt = "BOOL"
        elif t.dtype == torch.int64:
            dt = "I64"
        elif t.dtype == torch.uint8:
            dt = "U8"
        else:
            t = t.float().contiguous()
            dt = "F32"
        raw = t.numpy().tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # Pad header to 8-byte alignment with spaces per safetensors spec
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)

    # Independent read-back verification of header + byte offsets + exact data bytes
    raw_file = out_path.read_bytes()
    hdr_len = struct.unpack("<Q", raw_file[:8])[0]
    parsed = json.loads(raw_file[8 : 8 + hdr_len].decode("utf-8"))
    payload = raw_file[8 + hdr_len :]
    assert len(payload) == offset
    for name in sorted(state_dict.keys()):
        t = state_dict[name].detach().cpu().contiguous()
        if t.dtype not in (torch.float32, torch.bool, torch.int64, torch.uint8):
            t = t.float().contiguous()
        s, e = parsed[name]["data_offsets"]
        assert payload[s:e] == t.numpy().tobytes(), f"Round-trip byte mismatch for {name}"
    return len(raw_file), hashlib.sha256(raw_file).hexdigest()


def main():
    root = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        # K=16 Rattle-stabilized 1-pass (best rollback + final) & detached 2-pass (3 seeds)
        ("k16_v2_1pass_rollback_s6201.safetensors", root / "results_main/v2-1pass-6201.best.pt"),
        ("k16_v2_1pass_rollback_s6202.safetensors", root / "results_main/v2-1pass-6202.best.pt"),
        ("k16_v2_1pass_rollback_s6203.safetensors", root / "results_main/v2-1pass-6203.best.pt"),
        ("k16_v2_2pass_final_s6201.safetensors", root / "results_main/v2-2pass-6201.final.pt"),
        ("k16_v2_2pass_final_s6202.safetensors", root / "results_main/v2-2pass-6202.final.pt"),
        ("k16_v2_2pass_final_s6203.safetensors", root / "results_main/v2-2pass-6203.final.pt"),
        # K=32 4-arm checkpoints (3 seeds)
        ("k32_standard_s6201.safetensors", root / "results_k32/k32-standard-6201.final.pt"),
        ("k32_loop_bptt_s6201.safetensors", root / "results_k32/k32-loop-6201.final.pt"),
        ("k32_v2_1pass_rollback_s6201.safetensors", root / "results_k32/k32-1pass-6201.best.pt"),
        ("k32_v2_1pass_rollback_s6202.safetensors", root / "results_k32/k32-1pass-6202.best.pt"),
        ("k32_v2_1pass_rollback_s6203.safetensors", root / "results_k32/k32-1pass-6203.best.pt"),
        ("k32_v2_2pass_final_s6201.safetensors", root / "results_k32/k32-2pass-6201.final.pt"),
        ("k32_v2_2pass_final_s6202.safetensors", root / "results_k32/k32-2pass-6202.final.pt"),
        ("k32_v2_2pass_final_s6203.safetensors", root / "results_k32/k32-2pass-6203.final.pt"),
    ]
    manifest = []
    for fname, src in targets:
        if not src.exists():
            continue
        ck = torch.load(src, map_location="cpu", weights_only=False)
        meta = {
            "arm": str(ck.get("arm", "")),
            "depth_K": str(ck.get("depth", 16)),
            "seed": str(ck.get("seed", "")),
            "step": str(ck.get("step", "")),
            "format": "rattle-diffusionblocks-fp32-stability-v2",
        }
        sz, sha = save_safetensors_pure(ck["model"], out_dir / fname, metadata=meta)
        manifest.append({"file": fname, "bytes": sz, "sha256": sha, **meta})
        print(f"EXPORTED {fname:42s} {sz:8d} B  sha256={sha[:16]}...")
    (out_dir / "WEIGHTS_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("TOTAL_SAFETENSORS_EXPORTED:", len(manifest))


if __name__ == "__main__":
    main()
