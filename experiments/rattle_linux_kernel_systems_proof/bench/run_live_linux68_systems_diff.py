import ctypes, errno, hashlib, json, mmap, os, pathlib, platform, random, re, socket, struct, sys, tempfile, threading, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SO_PATH = pathlib.Path(os.environ.get("LINUX_SYSTEMS_SO", str(ROOT / "out/linux_systems_proved.so")))
RECEIPT_OUT = pathlib.Path(
    os.environ.get("LINUX_SYSTEMS_RECEIPT_OUT", str(ROOT / "receipts/LIVE_LINUX_68_SYSTEMS_DIFFERENTIAL_RECEIPT.json"))
)
RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)

lib = ctypes.CDLL(str(SO_PATH))
libc = ctypes.CDLL("libc.so.6", use_errno=True)
U64P = ctypes.POINTER(ctypes.c_uint64)

def ptr(a):
    return a.ctypes.data_as(U64P)

# Bind all 14 formally proved C-ABI exports
buddy_step = lib.rattle_linux_buddy_step
buddy_step.argtypes = [ctypes.c_uint64] * 4 + [U64P]
buddy_step.restype = ctypes.c_int64

slub_step = lib.rattle_linux_slub_step
slub_step.argtypes = [U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P]
slub_step.restype = ctypes.c_int64

cow_fork_step = lib.rattle_linux_cow_fork_step
cow_fork_step.argtypes = [ctypes.c_uint64] * 3 + [U64P]
cow_fork_step.restype = ctypes.c_int64

cow_wp_fault = lib.rattle_linux_cow_wp_fault
cow_wp_fault.argtypes = [ctypes.c_uint64] * 6 + [U64P]
cow_wp_fault.restype = ctypes.c_int64

pipe_merge_guard = lib.rattle_linux_pipe_merge_guard
pipe_merge_guard.argtypes = [ctypes.c_uint64, ctypes.c_uint64, U64P]
pipe_merge_guard.restype = ctypes.c_int64

skb_op = lib.rattle_linux_skb_op
skb_op.argtypes = [U64P, ctypes.c_uint64, ctypes.c_uint64, U64P]
skb_op.restype = ctypes.c_int64

tcp_window_check = lib.rattle_linux_tcp_window_check
tcp_window_check.argtypes = [ctypes.c_uint64] * 6 + [U64P]
tcp_window_check.restype = ctypes.c_int64

futex_wait_step = lib.rattle_linux_futex_wait_step
futex_wait_step.argtypes = [ctypes.c_uint64] * 3 + [U64P]
futex_wait_step.restype = ctypes.c_int64

futex_wake_step = lib.rattle_linux_futex_wake_step
futex_wake_step.argtypes = [ctypes.c_uint64] * 2 + [U64P]
futex_wake_step.restype = ctypes.c_int64

futex_requeue_step = lib.rattle_linux_futex_requeue_step
futex_requeue_step.argtypes = [ctypes.c_uint64] * 8 + [U64P]
futex_requeue_step.restype = ctypes.c_int64

lockdep_guard = lib.rattle_linux_lockdep_acquire_guard
lockdep_guard.argtypes = [ctypes.c_uint64] * 3 + [U64P]
lockdep_guard.restype = ctypes.c_int64

userns_map_uid = lib.rattle_linux_userns_map_uid
userns_map_uid.argtypes = [ctypes.c_uint64] * 4 + [U64P]
userns_map_uid.restype = ctypes.c_int64

posix_dac_check = lib.rattle_linux_posix_dac_check
posix_dac_check.argtypes = [ctypes.c_uint64] * 8 + [U64P]
posix_dac_check.restype = ctypes.c_int64

cgroup_mem_step = lib.rattle_linux_cgroup_mem_step
cgroup_mem_step.argtypes = [ctypes.c_uint64] * 6 + [U64P]
cgroup_mem_step.restype = ctypes.c_int64

out4 = np.zeros(4, dtype=np.uint64)
rng = random.Random(20261225)

receipt = {
    "kernel_release": platform.release(),
    "machine": platform.machine(),
    "linux_headers_verified": {},
    "subsystems": {},
}

# =============================================================================
# 0. Installed Linux 6.8 Header Constant Cross-Check
# =============================================================================
print("=== 0. Installed Linux 6.8 Kernel Header Constant Verification ===")
hdr_candidates = [
    pathlib.Path(f"/usr/src/linux-headers-{platform.release()}"),
    pathlib.Path("/usr/src/linux-headers-6.8.0-107"),
]
hdr_root = next((p for p in hdr_candidates if p.exists()), None)
expected_hdrs = [
    ("include/linux/mmzone.h", "MAX_PAGE_ORDER", 10),
    ("include/linux/pipe_fs_i.h", "PIPE_BUF_FLAG_CAN_MERGE", 0x10),
    ("include/uapi/linux/futex.h", "FUTEX_WAIT", 0),
    ("include/uapi/linux/futex.h", "FUTEX_WAKE", 1),
    ("include/uapi/linux/futex.h", "FUTEX_CMP_REQUEUE", 4),
    ("include/uapi/linux/futex.h", "FUTEX_CMP_REQUEUE_PI", 12),
    ("include/uapi/linux/futex.h", "FUTEX_PRIVATE_FLAG", 128),
    ("include/linux/fs.h", "MAY_EXEC", 1),
    ("include/linux/fs.h", "MAY_WRITE", 2),
    ("include/linux/fs.h", "MAY_READ", 4),
    ("include/linux/user_namespace.h", "UID_GID_MAP_MAX_BASE_EXTENTS", 5),
    ("include/linux/user_namespace.h", "UID_GID_MAP_MAX_EXTENTS", 340),
    ("include/net/tcp.h", "MAX_TCP_WINDOW", 32767),
    ("include/net/tcp.h", "TCP_MAX_WSCALE", 14),
]
hdr_verified = 0
if hdr_root is not None:
    for rel_path, macro, expected_val in expected_hdrs:
        p = hdr_root / rel_path
        if not p.exists():
            # Ubuntu splits arch/common headers between linux-headers-6.8.0-107 and -generic
            alt = pathlib.Path("/usr/src/linux-headers-6.8.0-107") / rel_path
            if alt.exists():
                p = alt
        txt = p.read_text(errors="replace")
        m = re.search(rf"#define\s+{macro}\s+(0x[0-9a-fA-F]+|\d+)", txt)
        assert m is not None, f"Macro {macro} not found in {p}"
        got = int(m.group(1), 0)
        assert got == expected_val, f"{macro}: expected {expected_val}, got {got}"
        receipt["linux_headers_verified"][macro] = {"file": rel_path, "value": got, "match": True}
        hdr_verified += 1
    print(f"  PASS: {hdr_verified}/{len(expected_hdrs)} Linux 6.8 header macros verified exact")
else:
    print("  NOTE: /usr/src/linux-headers not installed on this host; skipping header scan")

# =============================================================================
# 1. Physical Buddy Page Allocator (MAX_PAGE_ORDER=10) & SLUB Slab Allocator
# =============================================================================
print("=== 1. Buddy Page Allocator & SLUB Slab Allocator Differential Suite ===")
buddy_zones_checked = 0
for ln in pathlib.Path("/proc/buddyinfo").read_text().splitlines():
    parts = ln.split()
    if "zone" in parts:
        z_idx = parts.index("zone")
        counts = parts[z_idx + 2:]
        assert len(counts) == 11, f"Expected 11 orders (0..10), got {len(counts)}: {ln}"
        buddy_zones_checked += 1
assert buddy_zones_checked >= 1

buddy_checks = 0
for order in range(11):
    blk = 1 << order
    for q in range(16):
        pfn = (2 * q) * blk
        partner = (2 * q + 1) * blk
        assert buddy_step(0, pfn, order, 0, ptr(out4)) == 0
        assert int(out4[0]) == partner and int(out4[1]) == blk and int(out4[2]) == pfn
        if order > 0:
            assert buddy_step(1, pfn, order, 0, ptr(out4)) == 0
            assert int(out4[0]) == pfn and int(out4[1]) == pfn + (blk >> 1) and int(out4[3]) == order - 1
            # Misaligned PFN must be rejected
            assert buddy_step(0, pfn + 1, order, 0, ptr(out4)) == -22
        if order < 10:
            assert buddy_step(2, pfn, order, partner, ptr(out4)) == 0
            assert int(out4[0]) == pfn and int(out4[1]) == order + 1 and int(out4[2]) == 2 * blk
            # Non-partner coalesce MUST reject
            assert buddy_step(2, pfn, order, pfn + 2 * blk, ptr(out4)) == -22
        buddy_checks += 1
# Order > MAX_PAGE_ORDER (10) MUST be rejected
for bad_ord in (11, 12, 14, 32, 64, 65):
    assert buddy_step(0, 0, bad_ord, 0, ptr(out4)) == -22
    buddy_checks += 1

# Live /proc/slabinfo real SLUB geometry check + 1000-step randomized lockstep oracle
live_slub_caches_checked = 0
slabinfo_p = pathlib.Path("/proc/slabinfo")
if slabinfo_p.exists() and os.access(slabinfo_p, os.R_OK):
    st_arr = np.zeros(8, dtype=np.uint64)
    bm_arr = np.zeros(64, dtype=np.uint64)
    for ln in slabinfo_p.read_text().splitlines()[2:]:
        toks = ln.split()
        if len(toks) < 6:
            continue
        objsize, objperslab, pagesperslab = int(toks[3]), int(toks[4]), int(toks[5])
        slab_bytes = pagesperslab * 4096
        if 8 <= objsize <= 65536 and 1 <= objperslab <= 64 and slab_bytes <= 4194304:
            stride = slab_bytes // objperslab
            if stride >= objsize and stride <= 65536:
                rc = slub_step(ptr(st_arr), ptr(bm_arr), 0, slab_bytes, objsize, stride, ptr(out4))
                assert rc == 0 and int(out4[0]) == objperslab and int(out4[1]) <= slab_bytes
                live_slub_caches_checked += 1
                if live_slub_caches_checked >= 25:
                    break

st_arr = np.zeros(8, dtype=np.uint64)
bm_arr = np.zeros(64, dtype=np.uint64)
slab_bytes, obj_size, stride = 4096, 96, 128
assert slub_step(ptr(st_arr), ptr(bm_arr), 0, slab_bytes, obj_size, stride, ptr(out4)) == 0
cap = int(out4[0])
assert cap == 32
ref_bm = [0] * cap
slub_ops = 0
double_frees_blocked = 0
oob_blocked = 0
for _ in range(1000):
    kind = rng.choice(["alloc", "free", "double_free", "offset_ok", "offset_bad"])
    if kind == "alloc":
        idx = rng.randrange(cap)
        rc = slub_step(ptr(st_arr), ptr(bm_arr), 1, idx, 0, 0, ptr(out4))
        if ref_bm[idx] == 0:
            assert rc == 0 and int(out4[0]) == idx * stride and int(out4[1]) == idx * stride + obj_size
            ref_bm[idx] = 1
        else:
            assert rc == -12
    elif kind == "free":
        idx = rng.randrange(cap)
        rc = slub_step(ptr(st_arr), ptr(bm_arr), 2, idx, 0, 0, ptr(out4))
        if ref_bm[idx] == 1:
            assert rc == 0
            ref_bm[idx] = 0
        else:
            assert rc == -22
            double_frees_blocked += 1
    elif kind == "double_free":
        free_slots = [i for i, v in enumerate(ref_bm) if v == 0]
        if free_slots:
            idx = rng.choice(free_slots)
            assert slub_step(ptr(st_arr), ptr(bm_arr), 2, idx, 0, 0, ptr(out4)) == -22
            double_frees_blocked += 1
    elif kind == "offset_ok":
        idx = rng.randrange(cap)
        assert slub_step(ptr(st_arr), ptr(bm_arr), 3, idx * stride, 0, 0, ptr(out4)) == 0
        assert int(out4[0]) == idx
    else:
        bad_off = rng.choice([cap * stride, cap * stride + stride, 7, 129, 999999])
        assert slub_step(ptr(st_arr), ptr(bm_arr), 3, bad_off, 0, 0, ptr(out4)) == -22
        oob_blocked += 1
    assert int(st_arr[4]) == sum(ref_bm) and int(st_arr[4]) + int(st_arr[5]) == cap
    slub_ops += 1

receipt["subsystems"]["1_buddy_and_slub"] = {
    "status": "PASS",
    "live_proc_buddyinfo_zones_order0_to_10": buddy_zones_checked,
    "buddy_checks_passed": buddy_checks,
    "live_proc_slabinfo_caches_verified": live_slub_caches_checked,
    "slub_lockstep_ops": slub_ops,
    "double_frees_blocked": double_frees_blocked,
    "oob_and_misaligned_blocked": oob_blocked,
}
print(f"  PASS: {buddy_zones_checked} live buddyinfo zones (11 orders), {buddy_checks} buddy checks, {live_slub_caches_checked} live slabinfo caches, {slub_ops} SLUB ops ({double_frees_blocked} double-frees blocked)")

# =============================================================================
# 2. Copy-on-Write fork()/do_wp_page, GUP Pinning & Live Dirty-Pipe (CVE-2022-0847)
# =============================================================================
print("=== 2. Live Linux 6.8 CoW fork() Isolation, GUP Pinning & Dirty-Pipe Regression ===")
# Live Linux 6.8 MAP_PRIVATE + fork() CoW isolation test
orig_pattern = (b"PARENT_COW_PAGE_LINUX_68_" * 200)[:4096]
child_pattern = (b"CHILD_MUTATED_COW_FRAME__" * 200)[:4096]
mm = mmap.mmap(-1, 4096, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
mm.seek(0)
mm.write(orig_pattern[:4096])

# Rattle model of private fork
assert cow_fork_step(1, 0, 1, ptr(out4)) == 0
assert int(out4[0]) == 2 and int(out4[1]) == 0 and int(out4[2]) == 0

pid = os.fork()
if pid == 0:
    mm.seek(0)
    mm.write(child_pattern[:4096])
    mm.seek(0)
    ok = (mm.read(32) == child_pattern[:32])
    os._exit(0 if ok else 99)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
mm.seek(0)
parent_after = mm.read(4096)
mm.close()
assert parent_after == orig_pattern[:4096], "CoW isolation violated!"

# Verify Rattle do_wp_page model matches copy-on-write and GUP pinning (CVE-2020-29374)
assert cow_wp_fault(100, 200, 2, 2, 0, 1, ptr(out4)) == 0
assert int(out4[0]) == 2 and int(out4[1]) == 200 and int(out4[2]) == 1 and int(out4[3]) == 1
assert cow_wp_fault(100, 200, 1, 1, 0, 1, ptr(out4)) == 0
assert int(out4[0]) == 1 and int(out4[1]) == 100
assert cow_wp_fault(100, 200, 1, 1, 1, 1, ptr(out4)) == 0
assert int(out4[0]) == 2 and int(out4[1]) == 200  # CVE-2020-29374: GUP pin FORCES copy!
assert cow_wp_fault(100, 200, 1, 1, 0, 0, ptr(out4)) == -14  # Dirty COW RO VMA -> -EFAULT!
assert cow_wp_fault(100, 100, 2, 2, 0, 1, ptr(out4)) == -12  # fresh_pfn == old_pfn rejected!

# Live Linux 6.8 Dirty-Pipe (CVE-2022-0847) regression test via real libc.splice()
libc.splice.argtypes = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t, ctypes.c_uint,
]
libc.splice.restype = ctypes.c_ssize_t

with tempfile.TemporaryDirectory() as td:
    ro_path = pathlib.Path(td) / "ro_canary.bin"
    ro_orig = (b"LINUX_68_RO_PAGECACHE_CANARY_SAFE_" * 128)[:4096]
    ro_path.write_bytes(ro_orig)
    os.chmod(ro_path, 0o444)

    r_fd, w_fd = os.pipe()
    # Fill & drain 65536 bytes (exact CVE-2022-0847 precondition that sets CAN_MERGE on ring slots)
    chunk = b"A" * 4096
    for _ in range(16):
        os.write(w_fd, chunk)
    for _ in range(16):
        got = os.read(r_fd, 4096)
        assert len(got) == 4096

    # Splice 1 byte from read-only page-cache file into pipe, then attempt overwrite via write()
    file_fd = os.open(str(ro_path), os.O_RDONLY)
    off_in = ctypes.c_int64(0)
    n_spl = libc.splice(file_fd, ctypes.byref(off_in), w_fd, None, 1, 0)
    assert n_spl == 1, f"splice failed: {n_spl}, errno={ctypes.get_errno()}"
    os.write(w_fd, b"DIRTY_PIPE_OVERWRITE_ATTEMPT_68")
    os.close(file_fd)
    os.close(r_fd)
    os.close(w_fd)

    ro_after = ro_path.read_bytes()
    assert ro_after == ro_orig, "CRITICAL: Live Dirty-Pipe corrupted read-only file!"

# Exhaustive 512-case pipe_merge_guard verification (all flags 0..255 x is_page_cache in {0,1})
for fl in range(256):
    assert pipe_merge_guard(1, fl, ptr(out4)) == 0
    assert int(out4[0]) == 0 and (int(out4[1]) & 0x10) == 0
    assert pipe_merge_guard(0, fl, ptr(out4)) == 0
    assert int(out4[0]) == (1 if (fl & 0x10) else 0)

receipt["subsystems"]["2_cow_gup_and_dirty_pipe"] = {
    "status": "PASS",
    "live_cow_fork_isolation_verified": True,
    "cow_gup_cve2020_29374_forced_copy_verified": True,
    "live_splice_dirty_pipe_cve2022_0847_zero_corruption": True,
    "pipe_merge_flag_matrix_checks": 512,
}
print("  PASS: Live MAP_PRIVATE fork() CoW isolated, CVE-2020-29374 GUP forced copy, live splice() Dirty-Pipe 0 bytes corrupted, 512 flag checks")

# =============================================================================
# 3. Network sk_buff Packet Geometry & Live Linux 6.8 Loopback TCP Window Safety
# =============================================================================
print("=== 3. sk_buff Geometry & Live Linux 6.8 Loopback TCP + TCP_INFO Suite ===")
# Live loopback TCP stream + real kernel TCP_INFO window-scale check
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
port = srv.getsockname()[1]
srv.listen(1)

payload = os.urandom(65536)
recv_buf = []
def _srv_worker():
    conn, _ = srv.accept()
    rem = len(payload)
    chunks = []
    while rem > 0:
        d = conn.recv(min(rem, 4096))
        if not d:
            break
        chunks.append(d)
        rem -= len(d)
    recv_buf.append(b"".join(chunks))
    conn.close()

t_srv = threading.Thread(target=_srv_worker)
t_srv.start()
cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
cli.connect(("127.0.0.1", port))
cli.sendall(payload)
tcp_info_raw = cli.getsockopt(socket.IPPROTO_TCP, 11, 256)  # TCP_INFO = 11
tcpi_state, _, _, _, _, tcpi_options, wscale_byte = struct.unpack_from("<BBBBBBB", tcp_info_raw, 0)
snd_wscale = wscale_byte & 0x0F
rcv_wscale = (wscale_byte >> 4) & 0x0F
cli.close()
t_srv.join(timeout=5)
srv.close()
assert len(recv_buf) == 1 and hashlib.sha256(recv_buf[0]).digest() == hashlib.sha256(payload).digest()
assert snd_wscale <= 14 and rcv_wscale <= 14

# Verify Rattle TCP window gate accepts live wscale and rejects wscale=15 / half-space overflow
assert tcp_window_check(0, 0xFFFF_FF80, 0x0000_0020, 64, 65535 << min(rcv_wscale, 14), rcv_wscale, ptr(out4)) == 0
assert int(out4[0]) == 1 and int(out4[1]) == 0xA0
assert tcp_window_check(0, 0xFFFF_FF80, 0x0000_0020, 64, 65535, 15, ptr(out4)) == -22
assert tcp_window_check(0, 0, 100, 10, 1 << 31, 14, ptr(out4)) == -22

# 500-step randomized sk_buff lockstep oracle + 500 TCP wraparound/ACK checks
skb = np.array([100, 100, 100, 1700], dtype=np.uint64)
r_h, r_d, r_t, r_e = 100, 100, 100, 1700
assert skb_op(ptr(skb), 0, 64, ptr(out4)) == 0  # skb_reserve(64)
r_d += 64; r_t += 64
assert int(out4[0]) == 64 and int(out4[1]) == 0 and int(out4[2]) == 1536 and int(out4[3]) == 1600
skb_steps = 0
skb_blocked = 0
for _ in range(500):
    op = rng.choice([1, 2, 3, 4])
    ln = rng.randint(0, 200)
    rc = skb_op(ptr(skb), op, ln, ptr(out4))
    if op == 1:
        if r_t + ln <= r_e:
            r_t += ln
            assert rc == 0
        else:
            assert rc == -105; skb_blocked += 1
    elif op == 2:
        if ln <= r_d - r_h:
            r_d -= ln
            assert rc == 0
        else:
            assert rc == -105; skb_blocked += 1
    elif op == 3:
        if ln <= r_t - r_d:
            r_d += ln
            assert rc == 0
        else:
            assert rc == -105; skb_blocked += 1
    else:
        if ln <= r_t - r_d:
            r_t = r_d + ln
            assert rc == 0
        else:
            assert rc == -105; skb_blocked += 1
    assert [int(skb[0]), int(skb[1]), int(skb[2]), int(skb[3])] == [r_h, r_d, r_t, r_e]
    assert (r_d - r_h) + (r_t - r_d) + (r_e - r_t) == r_e - r_h
    skb_steps += 1

tcp_checks = 0
U32 = 1 << 32
for _ in range(500):
    rcv_nxt = rng.randrange(U32)
    off = rng.randrange(0, 100000)
    seq = (rcv_nxt + off) & (U32 - 1)
    seg_len = rng.randint(0, 4096)
    wnd = rng.randint(1024, 1 << 20)
    ws = rng.randint(0, 16)
    rc = tcp_window_check(0, rcv_nxt, seq, seg_len, wnd, ws, ptr(out4))
    exp = 0 if (ws <= 14 and off + seg_len <= wnd) else -22
    assert rc == exp
    # Cumulative ACK check
    in_flight = rng.randint(1, 65536)
    snd_nxt = (rcv_nxt + in_flight) & (U32 - 1)
    ack_off = rng.randint(0, in_flight + 200)
    ack = (rcv_nxt + ack_off) & (U32 - 1)
    rc_ack = tcp_window_check(1, rcv_nxt, ack, snd_nxt, wnd, 7, ptr(out4))
    assert rc_ack == (0 if ack_off <= in_flight else -22)
    if rc_ack == 0:
        assert int(out4[0]) == ack_off and int(out4[1]) == in_flight - ack_off
    tcp_checks += 1

receipt["subsystems"]["3_skb_and_tcp_window"] = {
    "status": "PASS",
    "live_loopback_tcp_bytes_verified": len(payload),
    "live_kernel_tcp_info_snd_wscale": snd_wscale,
    "live_kernel_tcp_info_rcv_wscale": rcv_wscale,
    "skb_lockstep_ops": skb_steps,
    "skb_panic_enobufs_blocked": skb_blocked,
    "tcp_wraparound_and_ack_checks": tcp_checks,
}
print(f"  PASS: Live loopback TCP 64 KiB + TCP_INFO (snd_wscale={snd_wscale}, rcv_wscale={rcv_wscale} <= 14), {skb_steps} skb ops ({skb_blocked} blocked), {tcp_checks} TCP wrap/ACK checks")

# =============================================================================
# 4. Live Linux 6.8 SYS_futex (202) Syscalls (CVE-2014-3153) & lockdep Hierarchy
# =============================================================================
print("=== 4. Live Linux 6.8 SYS_futex (WAIT/WAKE/CMP_REQUEUE) & lockdep Suite ===")
SYS_futex = 202
FUTEX_WAIT_PRIVATE = 0 | 128
FUTEX_WAKE_PRIVATE = 1 | 128
FUTEX_CMP_REQUEUE_PRIVATE = 4 | 128
FUTEX_CMP_REQUEUE_PI_PRIVATE = 12 | 128

def sys_futex(uaddr, op, val, val2=0, uaddr2=0, val3=0):
    rc = libc.syscall(
        ctypes.c_long(SYS_futex),
        ctypes.c_void_p(uaddr),
        ctypes.c_int(op),
        ctypes.c_uint32(val),
        ctypes.c_void_p(val2),
        ctypes.c_void_p(uaddr2),
        ctypes.c_uint32(val3),
    )
    err = ctypes.get_errno() if rc < 0 else 0
    return int(rc), int(err)

f1 = ctypes.c_uint32(7)
f2 = ctypes.c_uint32(0)
a1 = ctypes.addressof(f1)
a2 = ctypes.addressof(f2)

# A. FUTEX_WAIT mismatch -> live Linux 6.8 returns -EAGAIN (11) == Rattle -11
rc_k, err_k = sys_futex(a1, FUTEX_WAIT_PRIVATE, 9)
assert rc_k == -1 and err_k == errno.EAGAIN
assert futex_wait_step(7, 9, 0, ptr(out4)) == -11

# B. CVE-2014-3153 (Towelroot): FUTEX_CMP_REQUEUE_PI self-requeue (uaddr1 == uaddr2)
#    -> live Linux 6.8 returns -EINVAL (22) == Rattle -22!
rc_k, err_k = sys_futex(a1, FUTEX_CMP_REQUEUE_PI_PRIVATE, 1, 1, a1, 7)
assert rc_k == -1 and err_k == errno.EINVAL, f"Expected -EINVAL, got rc={rc_k}, err={err_k}"
assert futex_requeue_step(a1, a1, 7, 7, 1, 1, 2, 0, ptr(out4)) == -22

# C. FUTEX_CMP_REQUEUE val3 mismatch -> live Linux 6.8 returns -EAGAIN (11) == Rattle -11
rc_k, err_k = sys_futex(a1, FUTEX_CMP_REQUEUE_PRIVATE, 1, 1, a2, 999)
assert rc_k == -1 and err_k == errno.EAGAIN
assert futex_requeue_step(a1, a2, 7, 999, 1, 1, 2, 0, ptr(out4)) == -11

# D. Real multi-thread FUTEX_WAIT + FUTEX_WAKE exact waiter conservation
woke_flags = [False, False]
def _waiter(idx, addr, exp_val):
    r, e = sys_futex(addr, FUTEX_WAIT_PRIVATE, exp_val)
    if r == 0:
        woke_flags[idx] = True

threads = [threading.Thread(target=_waiter, args=(i, a1, 7)) for i in range(2)]
for t in threads:
    t.start()
time.sleep(0.08)

w1_k, _ = sys_futex(a1, FUTEX_WAKE_PRIVATE, 1)
assert w1_k == 1
assert futex_wake_step(1, 2, ptr(out4)) == 0 and int(out4[0]) == 1 and int(out4[1]) == 1

w2_k, _ = sys_futex(a1, FUTEX_WAKE_PRIVATE, 5)
assert w2_k == 1
assert futex_wake_step(5, 1, ptr(out4)) == 0 and int(out4[0]) == 1 and int(out4[1]) == 0

w3_k, _ = sys_futex(a1, FUTEX_WAKE_PRIVATE, 5)
assert w3_k == 0
assert futex_wake_step(5, 0, ptr(out4)) == 0 and int(out4[0]) == 0 and int(out4[1]) == 0
for t in threads:
    t.join(timeout=3)
assert all(woke_flags)

# E. Real 3-thread FUTEX_CMP_REQUEUE (1 woken + 2 moved to f2, then woken on f2!)
f1.value = 42
req_woke = [False, False, False]
def _req_waiter(idx):
    r, _ = sys_futex(a1, FUTEX_WAIT_PRIVATE, 42)
    if r == 0:
        req_woke[idx] = True

rthreads = [threading.Thread(target=_req_waiter, args=(i,)) for i in range(3)]
for t in rthreads:
    t.start()
time.sleep(0.08)

n_total_k, err_k = sys_futex(a1, FUTEX_CMP_REQUEUE_PRIVATE, 1, 2, a2, 42)
assert n_total_k == 3 and err_k == 0
assert futex_requeue_step(a1, a2, 42, 42, 1, 2, 3, 0, ptr(out4)) == 0
assert int(out4[0]) == 1 and int(out4[1]) == 2 and int(out4[2]) == 0 and int(out4[3]) == 2

n_f2_k, _ = sys_futex(a2, FUTEX_WAKE_PRIVATE, 10)
assert n_f2_k == 2
for t in rthreads:
    t.join(timeout=3)
assert all(req_woke)

# lockdep 200-case DAG vs inversion matrix
lockdep_checks = 0
for _ in range(200):
    r1 = rng.randint(0, 1000)
    r2 = rng.randint(0, 1000)
    assert lockdep_guard(0, r1, r2, ptr(out4)) == 0
    rc_ld = lockdep_guard(1, r1, r2, ptr(out4))
    assert rc_ld == (0 if r1 < r2 else -35)
    lockdep_checks += 1

receipt["subsystems"]["4_futex_and_lockdep"] = {
    "status": "PASS",
    "live_futex_wait_eagain_parity": True,
    "live_futex_cve2014_3153_self_requeue_einval_parity": True,
    "live_futex_requeue_val3_eagain_parity": True,
    "live_futex_wake_conservation_threads": 2,
    "live_futex_cmp_requeue_1wake_2move_verified": True,
    "lockdep_rank_inversion_checks": lockdep_checks,
}
print(f"  PASS: Live SYS_futex WAIT/WAKE/CMP_REQUEUE + CVE-2014-3153 -EINVAL + 3-thread live requeue parity + {lockdep_checks} lockdep checks")

# =============================================================================
# 5. Live UserNS unshare(CLONE_NEWUSER) uid_map, POSIX DAC/CAP_DAC_OVERRIDE & Cgroup v2
# =============================================================================
print("=== 5. Live Linux 6.8 UserNS uid_map, POSIX DAC/CAP_DAC_OVERRIDE & Cgroup v2 Suite ===")
# A. Live unshare(CLONE_NEWUSER) + /proc/self/uid_map verification
CLONE_NEWUSER = 0x10000000
host_uid = os.getuid()
r_p, w_p = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r_p)
    try:
        rc_u = libc.unshare(CLONE_NEWUSER)
        if rc_u != 0:
            os.write(w_p, f"ERR_UNSHARE:{ctypes.get_errno()}".encode())
            os._exit(1)
        pathlib.Path("/proc/self/setgroups").write_text("deny\n")
        pathlib.Path("/proc/self/uid_map").write_text(f"0 {host_uid} 1\n")
        ns_uid = os.getuid()
        umap = pathlib.Path("/proc/self/uid_map").read_text().strip()
        os.write(w_p, f"OK:{ns_uid}:{umap}".encode())
        os.close(w_p)
        os._exit(0)
    except Exception as ex:
        os.write(w_p, f"ERR:{ex}".encode())
        os.close(w_p)
        os._exit(2)

os.close(w_p)
child_msg = os.read(r_p, 1024).decode()
os.close(r_p)
_, st_u = os.waitpid(pid, 0)
assert os.WIFEXITED(st_u) and os.WEXITSTATUS(st_u) == 0 and child_msg.startswith("OK:0:"), f"userns failed: {child_msg}"

# Compare with Rattle userns_map_uid
assert userns_map_uid(0, 0, host_uid, 1, ptr(out4)) == 0 and int(out4[0]) == host_uid
assert userns_map_uid(1, 0, host_uid, 1, ptr(out4)) == -75 and int(out4[0]) == 0xFFFFFFFF  # unmapped -> INVALID_UID
assert userns_map_uid(0, 0, 100000, 65536, ptr(out4)) == 0 and int(out4[0]) == 100000 and int(out4[1]) == 0  # container root != host root!

# B. Live POSIX DAC + CAP_DAC_OVERRIDE matrix against real Linux 6.8 VFS os.access()
dac_modes = [0o000, 0o400, 0o200, 0o100, 0o600, 0o700, 0o644, 0o755, 0o040, 0o004, 0o001, 0o010, 0o070]
dac_live_checks = 0
with tempfile.TemporaryDirectory() as td:
    os.chmod(td, 0o755)
    td_p = pathlib.Path(td)
    test_objs = []
    for idx, mode in enumerate(dac_modes):
        fp = td_p / f"f_{idx:02d}"
        fp.write_text("x")
        os.chmod(fp, mode)
        dp = td_p / f"d_{idx:02d}"
        dp.mkdir()
        os.chmod(dp, mode)
        test_objs.append((fp, mode, 0))
        test_objs.append((dp, mode, 1))

    # Root CAP_DAC_OVERRIDE checks (if running as root)
    root_dac_checks = 0
    if os.geteuid() == 0:
        for obj_p, mode, is_dir in test_objs:
            for access_flag, req_mask in [(os.R_OK, 4), (os.W_OK, 2), (os.X_OK, 1)]:
                live_ok = os.access(obj_p, access_flag)
                rc_r = posix_dac_check(0, 0, 0, 0, mode, req_mask, 1, is_dir, ptr(out4))
                assert (rc_r == 0) == live_ok, f"Root DAC mismatch {obj_p} mode={oct(mode)} req={req_mask}: live={live_ok} rattle={rc_r}"
                root_dac_checks += 1
        # Explicit regular-file exec bit check even for root
        assert not os.access(td_p / "f_04", os.X_OK)  # 0o600 regular file DENIED X_OK even for root!
        assert os.access(td_p / "f_10", os.X_OK)      # 0o001 regular file ALLOWED X_OK for root!
        assert os.access(td_p / "d_00", os.X_OK)      # 0o000 directory ALLOWED X_OK for root!

    # Unprivileged UID 65534 (nobody) DAC checks in forked child (cap_dac_override=0)
    unpriv_dac_checks = 0
    if os.geteuid() == 0:
        # Also create owner=65534 and group=65534 files
        own_f = td_p / "own_nobody"
        own_f.write_text("x"); os.chown(own_f, 65534, 0); os.chmod(own_f, 0o600)
        grp_f = td_p / "grp_nobody"
        grp_f.write_text("x"); os.chown(grp_f, 0, 65534); os.chmod(grp_f, 0o040)
        dir_fd = os.open(td, os.O_RDONLY | os.O_DIRECTORY)
        r_d, w_d = os.pipe()
        cpid = os.fork()
        if cpid == 0:
            os.close(r_d)
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
            cnt = 0
            try:
                for obj_p, mode, is_dir in test_objs + [(own_f, 0o600, 0), (grp_f, 0o040, 0)]:
                    bname = obj_p.name
                    st = os.stat(bname, dir_fd=dir_fd)
                    for access_flag, req_mask in [(os.R_OK, 4), (os.W_OK, 2), (os.X_OK, 1)]:
                        live_ok = os.access(bname, access_flag, dir_fd=dir_fd)
                        rc_r = posix_dac_check(65534, 65534, st.st_uid, st.st_gid, mode, req_mask, 0, is_dir, ptr(out4))
                        assert (rc_r == 0) == live_ok, f"Unpriv DAC mismatch {bname} mode={oct(mode)} req={req_mask}: live={live_ok} rattle={rc_r}"
                        cnt += 1
                os.write(w_d, f"OK:{cnt}".encode())
                os.close(w_d)
                os.close(dir_fd)
                os._exit(0)
            except Exception as ex:
                os.write(w_d, f"ERR:{ex}".encode())
                os.close(w_d)
                os.close(dir_fd)
                os._exit(1)
        os.close(w_d)
        os.close(dir_fd)
        dmsg = os.read(r_d, 1024).decode()
        os.close(r_d)
        _, dst = os.waitpid(cpid, 0)
        assert os.WIFEXITED(dst) and os.WEXITSTATUS(dst) == 0 and dmsg.startswith("OK:"), f"Unpriv DAC failed: {dmsg}"
        unpriv_dac_checks = int(dmsg.split(":")[1])
    dac_live_checks = root_dac_checks + unpriv_dac_checks

# C. Live Cgroup v2 inspection + 200-step hierarchical memory.max accounting checks
cg_ctrl_p = pathlib.Path("/sys/fs/cgroup/cgroup.controllers")
cg_v2_controllers = cg_ctrl_p.read_text().strip().split() if cg_ctrl_p.exists() else []
cg_checks = 0
c_cur, c_max, p_cur, p_max = 0, 100000, 20000, 110000
oom_blocked = 0
for _ in range(200):
    if rng.random() < 0.65:
        delta = rng.randint(1, 25000)
        rc = cgroup_mem_step(0, c_cur, c_max, p_cur, p_max, delta, ptr(out4))
        if c_cur + delta <= c_max and p_cur + delta <= p_max:
            assert rc == 0 and int(out4[0]) == c_cur + delta and int(out4[1]) == p_cur + delta
            c_cur += delta
            p_cur += delta
        else:
            assert rc == -12 and int(out4[0]) == c_cur and int(out4[1]) == p_cur
            oom_blocked += 1
    else:
        delta = rng.randint(0, c_cur + 5000)
        rc = cgroup_mem_step(1, c_cur, c_max, p_cur, p_max, delta, ptr(out4))
        if delta <= c_cur:
            assert rc == 0 and int(out4[0]) == c_cur - delta and int(out4[1]) == p_cur - delta
            c_cur -= delta
            p_cur -= delta
        else:
            assert rc == -22
    assert c_cur <= p_cur and c_cur <= c_max and p_cur <= p_max
    cg_checks += 1

receipt["subsystems"]["5_userns_dac_and_cgroup"] = {
    "status": "PASS",
    "live_unshare_clone_newuser_uid_map_verified": True,
    "live_posix_dac_root_cap_override_checks": root_dac_checks,
    "live_posix_dac_unpriv_nobody_checks": unpriv_dac_checks,
    "live_posix_dac_total_checks": dac_live_checks,
    "live_cgroup_v2_controllers": cg_v2_controllers,
    "cgroup_hierarchy_ops": cg_checks,
    "cgroup_oom_enomem_blocked": oom_blocked,
}
print(f"  PASS: Live unshare(CLONE_NEWUSER) uid_map, {dac_live_checks} live POSIX DAC checks ({root_dac_checks} root + {unpriv_dac_checks} nobody), cgroup v2 ({','.join(cg_v2_controllers[:4])}) + {cg_checks} hierarchy ops ({oom_blocked} OOM blocked)")

RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n")
print("\nALL 5/5 LIVE LINUX 6.8 SYSTEMS DIFFERENTIAL SUITES PASSED!")
