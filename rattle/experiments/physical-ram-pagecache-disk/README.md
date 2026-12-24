# Rattle Physical RAM, OS Page-Cache (`mincore`), and Block-Device Disk I/O Proofs & Measurements

Directly separates and measures all five storage/memory layers on real Linux `/dev/sdb` block storage (`/mnt/geth-vol1`) using a 906B-width (`FF = 32,768`, 32 MiB/segment) activation-spill + fused `ReLU^2 -> RMSNorm` workload:

1. **Logical payload bytes** (`K * 32 MiB`, bit-exact 64-bit input & output checksum verified across all 5 modes).
2. **Process physical RAM** (`/proc/self/status` `VmHWM` + `getrusage` `ru_maxrss` in fresh isolated subprocesses).
3. **Hidden OS page-cache physical RAM** (`mincore()` exact resident 4 KiB page count on the spill file).
4. **Kernel storage-layer I/O** (`/proc/self/io` `read_bytes` / `write_bytes` vs syscall `rchar` / `wchar`).
5. **Hardware block-device traffic** (`/sys/block/sdb/stat` sector reads & writes x 512 B).

---

## 1. Formal Proofs (`PhysicalRamDisk.antt` + `main.rt`) & 4/4 Rejected Negative Mutants

Verified end-to-end via `rattle theorem` -> `rattle typing` -> `rattle verdict` (native `bench.elf` exits `42`):

- **`PhysicalRamDisk.antt`** (unbounded `Nat` + `RattleAssembly.Machine`):
  - `buffered-phys-ram-not-big-o-direct`: proves buffered spill physical RAM `(K+1)*B` (process slab + retained OS page cache) is NOT `BigO` of `O_DIRECT` constant `B` (`O(1)`).
  - `fused-cuts-disk-wear-3x` & `fused-disk-strictly-less`: proves fusing `ReLU^2 -> RMSNorm` cuts physical SSD spill bytes by `3x` (`3*S -> S`).
  - `align4k-multiple`, `align4k-ge`, `align4k-bounded-pad`: 4096-byte `O_DIRECT` alignment soundness.
  - `offset-fast-is-least-steps` & `offset-fast-halves-steps`: `RattleAssembly.Machine` `LeastSteps 2` optimality.
- **`main.rt`** (`#[total]`): `align_4k_up`, `hybrid_spill_physical_budget`, `spill_wear_savings`, `direct_sector_count`.
- **4/4 negative mutants rejected (`rc=1`):** `mutant_align4k.rt`, `mutant_spill_split.rt`, `mutant_disk_wear.rt`, `PhysicalRamDiskBad.antt`.

---

## 2. Measured Physical RAM, OS Page Cache & `/dev/sdb` Disk I/O (3-Trial Medians, Bit-Exact Parity)

### `K = 4` Segments (`128 MiB` Payload, `256 x 32,768` FP32 per Segment)

| Mode | Total (ms) | `VmHWM` | `mincore` PC (wr -> ev -> rd) | True Peak Phys RAM | `/proc/self/io` R / W | `/dev/sdb` Hardware R / W |
|---|---:|---:|---:|---:|---:|---:|
| `ram_materialized` (unfused 3x RAM) | 889.9 | 417.9 MiB | 0 -> 0 -> 0 MiB | 417.9 MiB | 0.0 / 0.0 MiB | 0.0 / 0.0 MiB |
| `disk_buffered_no_evict` (hidden RAM!) | 518.4 | 65.9 MiB | **128 -> 128 -> 128 MiB** | **193.9 MiB** | **0.0** / 128.0 MiB | **9.0 / 0.0 MiB** |
| `disk_fadvise_cold` (`fdatasync+DONTNEED`) | 1,254.3 | 65.9 MiB | 128 -> **0 -> 0 MiB** | 193.9 MiB (65.9 post) | 128.0 / 128.0 MiB | 128.0 / 128.2 MiB |
| **`disk_odirect_fused` (Rattle + `O_DIRECT`)** | **1,020.0** | **65.9 MiB** | **0 -> 0 -> 0 MiB** | **65.9 MiB** | 128.0 / 128.0 MiB | 128.0 / 128.1 MiB |
| `disk_odirect_unfused_3x` (3-buf SSD wear) | 2,972.4 | 129.9 MiB | 0 -> 0 -> 0 MiB | 129.9 MiB | 384.0 / 384.0 MiB | 384.0 / 384.1 MiB |

### `K = 8` Segments (`256 MiB` Payload, `256 x 32,768` FP32 per Segment)

| Mode | Total (ms) | `VmHWM` | `mincore` PC (wr -> ev -> rd) | True Peak Phys RAM | `/proc/self/io` R / W | `/dev/sdb` Hardware R / W |
|---|---:|---:|---:|---:|---:|---:|
| `ram_materialized` (unfused 3x RAM) | 1,631.9 | **801.9 MiB** | 0 -> 0 -> 0 MiB | **801.9 MiB** | 0.0 / 0.0 MiB | 0.0 / 0.1 MiB |
| `disk_buffered_no_evict` (hidden RAM!) | 984.6 | 65.9 MiB | **256 -> 256 -> 256 MiB** | **321.9 MiB** | **0.0** / 256.0 MiB | **0.0 / 0.0 MiB** |
| `disk_fadvise_cold` (`fdatasync+DONTNEED`) | 2,649.6 | 65.9 MiB | 256 -> **0 -> 0 MiB** | 321.9 MiB (65.9 post) | 256.0 / 256.0 MiB | 256.0 / 256.1 MiB |
| **`disk_odirect_fused` (Rattle + `O_DIRECT`)** | **1,689.5** | **65.9 MiB** | **0 -> 0 -> 0 MiB** | **65.9 MiB** | 256.0 / 256.0 MiB | 256.0 / 256.1 MiB |
| `disk_odirect_unfused_3x` (3-buf SSD wear) | 5,423.5 | 130.0 MiB | 0 -> 0 -> 0 MiB | 130.0 MiB | **768.0 / 768.0 MiB** | **768.0 / 768.1 MiB** |

### Key Systems Findings
1. **Why naive buffered spill lies:** `disk_buffered_no_evict` reports `VmHWM = 65.9 MiB` and `blkdev_write = 0.0 MiB`, hiding `256.0 MiB` in OS page cache (`mincore()` = `100%` resident, `321.9 MiB` true physical RAM scaling `Theta(K)`).
2. **`O_DIRECT` beats `fdatasync + POSIX_FADV_DONTNEED` on both RAM and speed:** `disk_odirect_fused` holds **65.9 MiB** true physical RAM flat across `K=4 -> 8` (**0.0 MiB** page cache continuously, **12.2x lower** than `ram_materialized` and **4.88x lower** than `fadvise` pre-evict peak) while running **1.57x faster** (`1,689.5 ms` vs `2,649.6 ms`) on real cold `/dev/sdb` traffic.
3. **Fusion cuts physical SSD wear 3.00x:** `disk_odirect_fused` writes/reads **256.1 MiB** vs `disk_odirect_unfused_3x` **768.1 MiB** on `/dev/sdb` and runs **3.21x faster** (`1,689.5 ms` vs `5,423.5 ms`) with identical 64-bit checksums.

## Reproduce
```bash
./build.sh
python3 verify_parity.py
```
