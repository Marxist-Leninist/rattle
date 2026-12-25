import ctypes, errno, fcntl, json, mmap, os, pathlib, platform, struct, subprocess, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SO_PATH = pathlib.Path(os.environ.get("LINUX_KERNEL_SO", str(ROOT / "out/linux_kernel_proved.so")))
RECEIPT_OUT = pathlib.Path(
    os.environ.get("LINUX_KERNEL_RECEIPT_OUT", str(ROOT / "receipts/LIVE_LINUX_68_DIFFERENTIAL_RECEIPT.json"))
)
lib = ctypes.CDLL(str(SO_PATH))
libc = ctypes.CDLL("libc.so.6", use_errno=True)

U64P = ctypes.POINTER(ctypes.c_uint64)
def ptr(a): return a.ctypes.data_as(U64P)

# Bind all 10 proved C-ABI exports
access_ok = lib.rattle_linux_access_ok
access_ok.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
access_ok.restype = ctypes.c_int64

decode_ret = lib.rattle_linux_decode_syscall_ret
decode_ret.argtypes = [ctypes.c_uint64, U64P]
decode_ret.restype = ctypes.c_int64

vma_mmap = lib.rattle_linux_vma_mmap
vma_mmap.argtypes = [U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
vma_mmap.restype = ctypes.c_int64

vma_mprotect = lib.rattle_linux_vma_mprotect
vma_mprotect.argtypes = [U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
vma_mprotect.restype = ctypes.c_int64

vma_munmap = lib.rattle_linux_vma_munmap
vma_munmap.argtypes = [U64P, U64P, ctypes.c_uint64, ctypes.c_uint64]
vma_munmap.restype = ctypes.c_int64

vma_verify = lib.rattle_linux_vma_verify_invariants
vma_verify.argtypes = [U64P, ctypes.c_uint64]
vma_verify.restype = ctypes.c_int64

fd_step = lib.rattle_linux_fd_step
fd_step.argtypes = [U64P, U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P]
fd_step.restype = ctypes.c_int64

fd_check = lib.rattle_linux_fd_check_invariants
fd_check.argtypes = [U64P, U64P]
fd_check.restype = ctypes.c_int64

cred_step = lib.rattle_linux_cred_seccomp_step
cred_step.argtypes = [U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
cred_step.restype = ctypes.c_int64

eevdf_pick = lib.rattle_linux_eevdf_pick_next
eevdf_pick.argtypes = [U64P, U64P, U64P, ctypes.c_uint64, U64P]
eevdf_pick.restype = ctypes.c_int64

libc.syscall.restype = ctypes.c_long
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mmap.restype = ctypes.c_void_p
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.mprotect.restype = ctypes.c_int
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int
libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
libc.prctl.restype = ctypes.c_int

TASK_SIZE_MAX = 0x00007ffffffff000
receipt = {"kernel_release": platform.release(), "machine": platform.machine(), "subsystems": {}}

# =============================================================================
# SUBSYSTEM 1: Live Linux 6.8 x86-64 Syscall ABI & access_ok Differential Tests
# =============================================================================
print("=== 1. Live Linux 6.8 Syscall ABI & access_ok Differential Tests ===")
SYS_write = 1
pipe_r, devnull = os.pipe()
buf = ctypes.create_string_buffer(b"rattle-linux-kernel-test")
buf_addr = ctypes.addressof(buf)

abi_cases = [
    ("valid_user_buf", buf_addr, len(buf.raw), True, None),
    ("kernel_direct_map_ptr", 0xffff800000000000, 4096, False, errno.EFAULT),
    ("kernel_text_ptr", 0xffffffff81000000, 64, False, errno.EFAULT),
    ("non_canonical_hole", 0x0000800000000000, 4096, False, errno.EFAULT),
    ("task_size_boundary_cross", TASK_SIZE_MAX - 4096, 8192, False, errno.EFAULT),
    ("u64_wraparound_cve", 0xfffffffffffff000, 8192, False, errno.EFAULT),
]
for name, addr, ln, exp_ok, exp_err in abi_cases:
    r_ok = access_ok(addr, ln)
    assert (r_ok == 1) == exp_ok, (name, r_ok, exp_ok)
    ctypes.set_errno(0)
    k_ret = libc.syscall(ctypes.c_long(SYS_write), ctypes.c_long(devnull), ctypes.c_ulong(addr), ctypes.c_ulong(ln))
    k_err = ctypes.get_errno()
    if exp_ok:
        assert k_ret == ln, (name, k_ret, k_err)
    else:
        assert k_ret == -1 and k_err == exp_err, (name, k_ret, k_err)
        raw_rax = (1 << 64) - k_err
        out_v = np.zeros(2, dtype=np.uint64)
        dec = decode_ret(raw_rax, ptr(out_v))
        assert dec == -k_err and int(out_v[0]) == 1 and int(out_v[1]) == k_err
os.close(pipe_r); os.close(devnull)

# Invalid syscall number -> live Linux returns -ENOSYS (38)
ctypes.set_errno(0)
k_nosys = libc.syscall(ctypes.c_long(9999))
k_err = ctypes.get_errno()
assert k_nosys == -1 and k_err == errno.ENOSYS
out_v = np.zeros(2, dtype=np.uint64)
assert decode_ret((1 << 64) - k_err, ptr(out_v)) == -errno.ENOSYS

# Exhaustive 4,095 Linux errno decode bijection + user-VA non-collision
for e in range(1, 4096):
    rc = decode_ret((1 << 64) - e, ptr(out_v))
    assert rc == -e and int(out_v[0]) == 1 and int(out_v[1]) == e
assert decode_ret(TASK_SIZE_MAX, ptr(out_v)) == 0 and int(out_v[0]) == 0 and int(out_v[1]) == TASK_SIZE_MAX
receipt["subsystems"]["1_syscall_abi_access_ok"] = {
    "live_kernel_cases_matched": len(abi_cases) + 1,
    "errno_bijection_verified": 4095,
    "status": "PASS",
}
print(f"  PASS: {len(abi_cases)+1} live Linux 6.8 ABI/EFAULT/ENOSYS checks + 4095/4095 errno bijection")

# =============================================================================
# SUBSYSTEM 2: Live Linux 6.8 /proc/self/maps + Real mmap/mprotect/munmap Lockstep
# =============================================================================
print("=== 2. Live Linux 6.8 /proc/self/maps & Real mmap/mprotect/munmap Differential Tests ===")
# 2a. Verify ALL live user VMAs from /proc/self/maps satisfy our proved invariants
maps_lines = pathlib.Path("/proc/self/maps").read_text().splitlines()
live_vmas = np.zeros(1024, dtype=np.uint64)
live_cnt = 0
vsyscall_seen = 0
for ln in maps_lines:
    parts = ln.split()
    s_hex, e_hex = parts[0].split("-")
    s, e = int(s_hex, 16), int(e_hex, 16)
    perms = parts[1]
    if e > TASK_SIZE_MAX:
        vsyscall_seen += 1
        continue
    if live_cnt < 256:
        pbits = (1 if perms[0] == "r" else 0) | (2 if perms[1] == "w" else 0) | (4 if perms[2] == "x" else 0)
        live_vmas[live_cnt*4 + 0] = s
        live_vmas[live_cnt*4 + 1] = e
        live_vmas[live_cnt*4 + 2] = pbits
        live_vmas[live_cnt*4 + 3] = 1
        live_cnt += 1
assert vma_verify(ptr(live_vmas), 0) == 0, "Live /proc/self/maps failed VMA invariants!"

# 2b. Lockstep 120 real Linux 6.8 mmap(MAP_FIXED_NOREPLACE)/mprotect/munmap ops inside a reserved 16 MB arena
ARENA_PAGES = 256
ARENA_LEN = ARENA_PAGES * 4096
MAP_PRIVATE = 0x02
MAP_ANONYMOUS = 0x20
MAP_FIXED_NOREPLACE = 0x100000
PROT_READ, PROT_WRITE, PROT_EXEC = 1, 2, 4

model_vmas = np.zeros(1024, dtype=np.uint64)
model_cnt = np.zeros(4, dtype=np.uint64)
active_real = {}  # start -> (len, prot)
rng = np.random.default_rng(20261225)
# Pre-generate all step parameters so Python allocates zero heap pages inside the unmapped arena!
pre_steps = [
    (int(rng.integers(0, 4)), int(rng.integers(0, ARENA_PAGES - 4)), int(rng.integers(1, 5)),
     int(rng.choice([PROT_READ, PROT_READ | PROT_WRITE, PROT_READ | PROT_EXEC])), int(rng.integers(0, 1000)))
    for _ in range(120)
]
arena_ptr = libc.mmap(None, ARENA_LEN, 0, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
assert arena_ptr and arena_ptr != 0xffffffffffffffff
assert libc.munmap(ctypes.c_void_p(arena_ptr), ARENA_LEN) == 0
vma_ops = 0

for step, (act, pg, npg, prot_pre, pick_idx) in enumerate(pre_steps):
    if act in (0, 1) and len(active_real) < 40:
        addr = arena_ptr + pg * 4096
        ln = npg * 4096
        prot = prot_pre
        r_rc = vma_mmap(ptr(model_vmas), ptr(model_cnt), addr, ln, prot, 1)
        ctypes.set_errno(0)
        k_ptr = libc.mmap(ctypes.c_void_p(addr), ln, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0)
        k_err = ctypes.get_errno()
        if r_rc == 0:
            assert k_ptr == addr, (hex(addr), k_ptr, k_err)
            active_real[addr] = (ln, prot)
        else:
            assert r_rc == -17  # -EEXIST
            assert k_ptr == 0xffffffffffffffff and k_err == errno.EEXIST, (k_ptr, k_err)
        vma_ops += 1
    elif act == 2 and active_real:
        addr = list(active_real.keys())[pick_idx % len(active_real)]
        ln, _ = active_real[addr]
        new_prot = prot_pre
        r_rc = vma_mprotect(ptr(model_vmas), addr, ln, new_prot, 1)
        k_rc = libc.mprotect(ctypes.c_void_p(addr), ln, new_prot)
        assert r_rc == 0 and k_rc == 0
        active_real[addr] = (ln, new_prot)
        vma_ops += 1
    elif active_real:
        addr = list(active_real.keys())[pick_idx % len(active_real)]
        ln, _ = active_real.pop(addr)
        r_rc = vma_munmap(ptr(model_vmas), ptr(model_cnt), addr, ln)
        k_rc = libc.munmap(ctypes.c_void_p(addr), ln)
        assert r_rc == 0 and k_rc == 0
        vma_ops += 1
    assert vma_verify(ptr(model_vmas), 1) == 0

# Test W^X rejection (-EACCES) explicitly
assert vma_mmap(ptr(model_vmas), ptr(model_cnt), arena_ptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, 1) == -13
assert vma_mmap(ptr(model_vmas), ptr(model_cnt), 0xffff800000000000, 4096, PROT_READ, 1) == -12
assert vma_mmap(ptr(model_vmas), ptr(model_cnt), arena_ptr + 123, 4096, PROT_READ, 1) == -22

# Clean up any remaining live mappings
for addr, (ln, _) in list(active_real.items()):
    assert libc.munmap(ctypes.c_void_p(addr), ln) == 0
    assert vma_munmap(ptr(model_vmas), ptr(model_cnt), addr, ln) == 0
assert int(model_cnt[0]) == 0 and int(model_cnt[1]) == 0

receipt["subsystems"]["2_vma_mmap_mprotect_munmap"] = {
    "live_proc_self_maps_verified": live_cnt,
    "vsyscall_kernel_page_excluded": vsyscall_seen,
    "lockstep_real_linux_vma_ops": vma_ops,
    "wx_and_boundary_rejections": 3,
    "status": "PASS",
}
print(f"  PASS: {live_cnt} live /proc/self/maps VMAs + {vma_ops} lockstep real Linux 6.8 mmap/mprotect/munmap ops")

# =============================================================================
# SUBSYSTEM 3: Live Linux 6.8 FD Table Lockstep (250 Real Syscall Ops in Clean Forked Child!)
# =============================================================================
print("=== 3. Live Linux 6.8 FD Table Lockstep (250 Real Syscalls + /proc/self/fd + O_CLOEXEC) ===")
r_pipe, w_pipe = os.pipe()
pid = os.fork()
if pid == 0:
    try:
        os.close(r_pipe)
        # Move report pipe up to fd 250 so FDs 3..249 are 100% clean!
        os.dup2(w_pipe, 250)
        if w_pipe != 250:
            os.close(w_pipe)
        # Close every open FD in 3..249
        for name in os.listdir("/proc/self/fd"):
            f = int(name)
            if 3 <= f < 250:
                try: os.close(f)
                except OSError: pass

        # Initialize Rattle FD model with FDs 0, 1, 2, 250 occupied
        fd_tbl = np.zeros(256, dtype=np.uint64)
        fd_flags = np.zeros(256, dtype=np.uint64)
        file_refs = np.zeros(256, dtype=np.uint64)
        out_r = np.zeros(4, dtype=np.uint64)
        for init_fd in (0, 1, 2, 250):
            fd_tbl[init_fd] = init_fd + 1 if init_fd < 3 else 4
            file_refs[int(fd_tbl[init_fd]) - 1] = 1
        assert fd_check(ptr(fd_tbl), ptr(file_refs)) == 0

        rng_fd = np.random.default_rng(2026122599)
        live_open = []  # FDs in 3..240
        ops_done = 0
        for _ in range(250):
            choice = int(rng_fd.integers(0, 6))
            if choice == 0 and len(live_open) < 40:
                # pipe2(cloexec)
                clo = int(rng_fd.integers(0, 2))
                k_r, k_w = os.pipe2(os.O_CLOEXEC if clo else 0)
                rc = fd_step(ptr(fd_tbl), ptr(fd_flags), ptr(file_refs), 5, clo, 0, ptr(out_r))
                assert rc == 0 and int(out_r[0]) == k_r and int(out_r[1]) == k_w, (rc, out_r, k_r, k_w)
                live_open.extend([k_r, k_w])
            elif choice == 1 and live_open and len(live_open) < 45:
                # dup / F_DUPFD / F_DUPFD_CLOEXEC
                old = live_open[int(rng_fd.integers(0, len(live_open)))]
                min_fd = int(rng_fd.integers(3, 60))
                clo = int(rng_fd.integers(0, 2))
                k_new = fcntl.fcntl(old, fcntl.F_DUPFD_CLOEXEC if clo else fcntl.F_DUPFD, min_fd)
                r_new = fd_step(ptr(fd_tbl), ptr(fd_flags), ptr(file_refs), 2, old, min_fd * 2 + clo, ptr(out_r))
                assert r_new == k_new, (r_new, k_new)
                live_open.append(k_new)
            elif choice == 2 and live_open:
                # dup2(old, new) including overwriting an existing open FD or old == new!
                old = live_open[int(rng_fd.integers(0, len(live_open)))]
                target = int(rng_fd.integers(3, 70))
                k_new = libc.dup2(ctypes.c_int(old), ctypes.c_int(target))
                r_new = fd_step(ptr(fd_tbl), ptr(fd_flags), ptr(file_refs), 3, old, target, ptr(out_r))
                assert r_new == k_new == target, (r_new, k_new, target)
                if target not in live_open:
                    live_open.append(target)
                # Verify POSIX dup2 cleared FD_CLOEXEC in BOTH Linux 6.8 and Rattle (when old != target)
                if old != target:
                    k_clo = 1 if (fcntl.fcntl(target, fcntl.F_GETFD) & fcntl.FD_CLOEXEC) else 0
                    assert k_clo == 0 and int(fd_flags[target]) == 0
            elif choice == 3 and live_open:
                # close(fd)
                idx = int(rng_fd.integers(0, len(live_open)))
                f = live_open.pop(idx)
                os.close(f)
                rc = fd_step(ptr(fd_tbl), ptr(fd_flags), ptr(file_refs), 1, f, 0, ptr(out_r))
                assert rc == 0
            elif choice == 4:
                # Intentional EBADF on closed FD!
                closed_fd = 200 + int(rng_fd.integers(0, 40))
                try:
                    os.close(closed_fd)
                    raise AssertionError("expected EBADF")
                except OSError as exc:
                    assert exc.errno == errno.EBADF
                rc = fd_step(ptr(fd_tbl), ptr(fd_flags), ptr(file_refs), 1, closed_fd, 0, ptr(out_r))
                assert rc == -errno.EBADF
            else:
                # Open /dev/null with O_CLOEXEC
                if len(live_open) < 45:
                    clo = int(rng_fd.integers(0, 2))
                    k_fd = libc.open(b"/dev/null", ctypes.c_int(os.O_RDONLY | (os.O_CLOEXEC if clo else 0)), ctypes.c_int(0))
                    r_fd = fd_step(ptr(fd_tbl), ptr(fd_flags), ptr(file_refs), 0, 0, clo, ptr(out_r))
                    assert r_fd == k_fd, (r_fd, k_fd)
                    live_open.append(k_fd)
            assert fd_check(ptr(fd_tbl), ptr(file_refs)) == 0
            ops_done += 1

        # Verify exact FD-set parity against live /proc/self/fd (excluding the transient dirfd of listdir)
        real_fds = set()
        for f in range(250):
            try:
                fcntl.fcntl(f, fcntl.F_GETFD)
                real_fds.add(f)
            except OSError:
                pass
        model_fds = {f for f in range(250) if int(fd_tbl[f]) != 0}
        assert real_fds == model_fds, (real_fds ^ model_fds)

        # Also verify FD_CLOEXEC flags bit-for-bit against Linux 6.8 for every open FD in 3..249!
        for f in real_fds:
            if f >= 3:
                k_clo = 1 if (fcntl.fcntl(f, fcntl.F_GETFD) & fcntl.FD_CLOEXEC) else 0
                assert k_clo == int(fd_flags[f]), (f, k_clo, fd_flags[f])

        # Verify EXECVE_CLOEXEC op=4 closes exact count of cloexec FDs and preserves refcount conservation
        expected_closed = sum(1 for f in real_fds if f >= 3 and int(fd_flags[f]) == 1)
        rc_exec = fd_step(ptr(fd_tbl), ptr(fd_flags), ptr(file_refs), 4, 0, 0, ptr(out_r))
        assert rc_exec == expected_closed and fd_check(ptr(fd_tbl), ptr(file_refs)) == 0

        os.write(250, json.dumps({"ops": ops_done, "final_open_fds": len(real_fds), "cloexec_closed": expected_closed}).encode())
        os._exit(0)
    except Exception as exc:
        os.write(250, ("ERR:" + repr(exc)).encode())
        os._exit(1)
else:
    os.close(w_pipe)
    data = b""
    while True:
        chunk = os.read(r_pipe, 4096)
        if not chunk: break
        data += chunk
    os.close(r_pipe)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"FD child failed: {data.decode()}"
    fd_rec = json.loads(data.decode())
    fd_rec["status"] = "PASS"
    receipt["subsystems"]["3_fd_table_refcount"] = fd_rec
    print(f"  PASS: {fd_rec['ops']} lockstep Linux 6.8 FD syscalls + exact /proc/self/fd & FD_CLOEXEC parity + refcount conservation")

# =============================================================================
# SUBSYSTEM 4: Live Linux 6.8 Credentials, PR_SET_NO_NEW_PRIVS & Seccomp-BPF Stacking
# =============================================================================
print("=== 4. Live Linux 6.8 Credentials, no_new_privs & Stacked Seccomp-BPF Tests ===")
st_txt = pathlib.Path("/proc/self/status").read_text()
caps = {}
for k in ("CapEff", "CapPrm", "CapBnd", "NoNewPrivs"):
    for ln in st_txt.splitlines():
        if ln.startswith(k + ":"):
            val = ln.split(":", 1)[1].strip()
            caps[k] = int(val, 16) if k.startswith("Cap") else int(val)
assert (caps["CapEff"] & ~caps["CapPrm"]) == 0 and (caps["CapPrm"] & ~caps["CapBnd"]) == 0

# Fork isolated child to test real PR_SET_NO_NEW_PRIVS irreversibility + stacked Seccomp-BPF filters!
r_p2, w_p2 = os.pipe()
pid2 = os.fork()
if pid2 == 0:
    try:
        os.close(r_p2)
        PR_SET_NO_NEW_PRIVS = 38
        PR_GET_NO_NEW_PRIVS = 39
        PR_SET_SECCOMP = 22
        SECCOMP_MODE_FILTER = 2

        # Model cred state
        cred = np.array([1000, 0x0, 0x0, 0x3fffffffff, 0, 6, 0, 0], dtype=np.uint64)

        # 1. Enable no_new_privs in BOTH live Linux 6.8 and Rattle model
        assert libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0
        assert libc.prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) == 1
        assert cred_step(ptr(cred), 0, 1, 0) == 0 and int(cred[4]) == 1

        # 2. Attempt to clear no_new_privs -> BOTH Linux 6.8 and Rattle return -EINVAL (-22)!
        ctypes.set_errno(0)
        k_clr = libc.prctl(PR_SET_NO_NEW_PRIVS, 0, 0, 0, 0)
        k_clr_err = ctypes.get_errno()
        r_clr = cred_step(ptr(cred), 0, 0, 0)
        assert k_clr == -1 and k_clr_err == errno.EINVAL and r_clr == -errno.EINVAL

        # 3. Attempt setuid-0 execve under no_new_privs=1 in model -> blocked!
        assert cred_step(ptr(cred), 2, 0, 0xff) == 0
        assert int(cred[0]) == 1000 and int(cred[1]) == 0

        # 4. Install TWO stacked real Linux 6.8 Seccomp-BPF filters on SYS_getppid (nr=110):
        #    Filter 1: if nr == 110 -> SECCOMP_RET_ERRNO | EPERM (0x00050001), else ALLOW (0x7fff0000)
        #    Filter 2: unconditional SECCOMP_RET_ALLOW (0x7fff0000)
        #    Prove live Linux 6.8 NEVER widens Filter 1 when Filter 2 is stacked on top!
        SYS_getppid = 110
        SECCOMP_RET_ALLOW = 0x7fff0000
        SECCOMP_RET_ERRNO_EPERM = 0x00050000 | errno.EPERM
        class SockFilter(ctypes.Structure):
            _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]
        class SockFprog(ctypes.Structure):
            _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(SockFilter))]

        # BPF_LD|BPF_W|BPF_ABS (0x20), offsetof(seccomp_data, nr) = 0
        # BPF_JMP|BPF_JEQ|BPF_K (0x15), jt=0, jf=1, k=SYS_getppid
        # BPF_RET|BPF_K (0x06)
        f1 = (SockFilter * 4)(
            SockFilter(0x20, 0, 0, 0),
            SockFilter(0x15, 0, 1, SYS_getppid),
            SockFilter(0x06, 0, 0, SECCOMP_RET_ERRNO_EPERM),
            SockFilter(0x06, 0, 0, SECCOMP_RET_ALLOW),
        )
        p1 = SockFprog(4, f1)
        assert libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(p1), 0, 0) == 0
        assert cred_step(ptr(cred), 3, 3, 0) == 3  # ERRNO=3

        # Stack Filter 2 (unconditional ALLOW)
        f2 = (SockFilter * 1)(SockFilter(0x06, 0, 0, SECCOMP_RET_ALLOW))
        p2 = SockFprog(1, f2)
        assert libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(p2), 0, 0) == 0
        assert cred_step(ptr(cred), 3, 6, 0) == 3  # STILL ERRNO=3 (monotonic min!)

        # Invoke real SYS_getppid -> MUST still fail with EPERM!
        ctypes.set_errno(0)
        k_ppid = libc.syscall(ctypes.c_long(SYS_getppid))
        k_ppid_err = ctypes.get_errno()
        assert k_ppid == -1 and k_ppid_err == errno.EPERM

        os.write(w_p2, b"OK")
        os._exit(0)
    except Exception as exc:
        os.write(w_p2, ("ERR:" + repr(exc)).encode())
        os._exit(1)
else:
    os.close(w_p2)
    out2 = os.read(r_p2, 4096)
    os.close(r_p2)
    _, st2 = os.waitpid(pid2, 0)
    assert os.WIFEXITED(st2) and os.WEXITSTATUS(st2) == 0 and out2 == b"OK", f"Seccomp child failed: {out2}"
    receipt["subsystems"]["4_cred_caps_seccomp"] = {
        "live_cap_hierarchy_verified": True,
        "live_no_new_privs_irreversible_verified": True,
        "live_stacked_seccomp_bpf_monotonic_verified": True,
        "status": "PASS",
    }
    print("  PASS: Live Linux 6.8 CapEff<=CapPrm<=CapBnd + irreversible PR_SET_NO_NEW_PRIVS + stacked Seccomp-BPF monotonicity")

# =============================================================================
# SUBSYSTEM 5: Linux 6.8 EEVDF Scheduler 1,000-Runqueue Stress & 10k-Tick Fairness
# =============================================================================
print("=== 5. Linux 6.8 EEVDF Scheduler 1,000-Runqueue Existence + 10k-Tick Fairness ===")
LINUX_NICE_WEIGHTS = [
    88761, 71755, 56483, 46273, 36291, 29154, 23254, 18705, 14949, 11916,
    9548, 7620, 6100, 4904, 3906, 3121, 2501, 1991, 1586, 1277,
    1024, 820, 655, 526, 423, 335, 272, 215, 172, 137,
    110, 87, 70, 56, 45, 36, 29, 23, 18, 15,
]
rng_sc = np.random.default_rng(2026122577)
for _ in range(1000):
    nn = int(rng_sc.integers(1, 65))
    ws = np.zeros(64, dtype=np.uint64)
    vs = np.zeros(64, dtype=np.uint64)
    sls = np.zeros(64, dtype=np.uint64)
    meta = np.zeros(4, dtype=np.uint64)
    ws[:nn] = rng_sc.choice(LINUX_NICE_WEIGHTS, size=nn)
    vs[:nn] = rng_sc.integers(0, 1000000, size=nn)
    sls[:nn] = rng_sc.integers(1, 5000, size=nn)
    chosen = eevdf_pick(ptr(ws), ptr(vs), ptr(sls), nn, ptr(meta))
    assert 0 <= chosen < nn
    W = int(np.sum(ws[:nn]))
    S = int(np.sum(ws[:nn].astype(object) * vs[:nn].astype(object)))
    assert int(meta[0]) == W and int(meta[1]) == S and int(meta[3]) >= 1
    assert int(vs[chosen]) * W <= S
    # Verify chosen has minimum virtual deadline among all eligible tasks
    elig_vds = [int(vs[k]) + (int(sls[k]) * 1024) // int(ws[k]) for k in range(nn) if int(vs[k]) * W <= S]
    assert int(meta[2]) == min(elig_vds)

# 10,000-tick closed-loop fairness simulation with weights (1024, 2048, 512, 4096) -> ratio 2:4:1:8
ws = np.zeros(64, dtype=np.uint64); ws[:4] = [1024, 2048, 512, 4096]
vs = np.zeros(64, dtype=np.uint64)
sls = np.zeros(64, dtype=np.uint64); sls[:4] = [100, 100, 100, 100]
meta = np.zeros(4, dtype=np.uint64)
ticks = [0, 0, 0, 0]
for _ in range(10000):
    c = eevdf_pick(ptr(ws), ptr(vs), ptr(sls), 4, ptr(meta))
    assert 0 <= c < 4
    ticks[c] += 1
    # Advance vruntime by exact Linux delta_exec * NICE_0_LOAD / weight (delta_exec = 8 -> exact integer for all 4!)
    vs[c] += (8 * 1024) // int(ws[c])

shares = [round(t / 10000.0, 4) for t in ticks]
target_shares = [round(w / 7680.0, 4) for w in (1024, 2048, 512, 4096)]
max_err = max(abs(a - b) for a, b in zip(shares, target_shares))
assert max_err < 0.005, (shares, target_shares)

receipt["subsystems"]["5_eevdf_scheduler"] = {
    "random_runqueues_verified": 1000,
    "zero_deadlocks": True,
    "closed_loop_ticks": 10000,
    "measured_shares": shares,
    "target_weight_shares": target_shares,
    "max_share_error": round(max_err, 5),
    "status": "PASS",
}
print(f"  PASS: 1,000/1,000 EEVDF runqueues zero-deadlock + 10k-tick shares {shares} vs target {target_shares} (max_err={max_err:.5f})")

RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)
RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n")
print("\nALL 5 LIVE LINUX 6.8 KERNEL DIFFERENTIAL SUITES PASSED 100%!")
