# SPDX-License-Identifier: Apache-2.0
import ctypes, errno, fcntl, os, random, subprocess, tempfile
from pathlib import Path

base = Path(__file__).resolve().parent
bridge = ctypes.CDLL(str(base / "bridge.so"))
bridge.rt_weights_open.argtypes = [ctypes.c_int32, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
bridge.rt_weights_read.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
bridge.rt_weights_drop.argtypes = [ctypes.c_size_t]
bridge.rt_weights_drop.restype = None
fixture = bytes(range(256)) * 33
flags = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL
fd = os.memfd_create("synthetic-weights", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
opened = ctypes.c_size_t(0)
try:
    assert os.write(fd, fixture) == len(fixture)
    assert bridge.rt_weights_open(fd, len(fixture), ctypes.byref(opened)) == errno.EPERM
    assert opened.value == 0
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, flags)
    for f in (lambda: os.pwrite(fd, b"x", 0),
              lambda: os.ftruncate(fd, len(fixture)-1),
              lambda: os.ftruncate(fd, len(fixture)+1)):
        try:
            f()
        except OSError as e:
            assert e.errno == errno.EPERM
        else:
            raise AssertionError("seals did not hold")
    for wrong in (0, 1, len(fixture)-1, len(fixture)+1, 2**64-1):
        assert bridge.rt_weights_open(fd, wrong, ctypes.byref(opened)) == errno.EINVAL
        assert opened.value == 0
    with tempfile.TemporaryFile() as disk:
        disk.write(fixture)
        disk.flush()
        assert bridge.rt_weights_open(disk.fileno(), len(fixture), ctypes.byref(opened)) != 0
    assert bridge.rt_weights_open(-1, len(fixture), ctypes.byref(opened)) == errno.EBADF
    assert bridge.rt_weights_open(fd, len(fixture), ctypes.byref(opened)) == 0
    native = base / "build" / "app"
    if native.is_file():
        result = subprocess.check_output([native, str(fd), str(len(fixture))], pass_fds=(fd,), text=True)
        assert result.strip() == "READ-OK", result
        result = subprocess.check_output([native, str(fd), "1"], pass_fds=(fd,), text=True)
        assert result.strip() == "REJECT 22", result
        result = subprocess.check_output([native, "-1", str(len(fixture))], text=True)
        assert result.strip() == "REJECT 9", result
        print("Rattle native accept/read/bounds/reject passed")
    else:
        raise AssertionError("native build missing")
finally:
    os.close(fd)
# The mapping owns its VMA and remains valid after the source descriptor closes.
try:
    rng = random.Random(829)
    for _ in range(1000):
        n = rng.randrange(513)
        start = rng.randrange(len(fixture)-n+1)
        raw = ctypes.create_string_buffer(n)
        assert bridge.rt_weights_read(opened.value, start, raw, n) == 0
        assert raw.raw == fixture[start:start+n]
    assert bridge.rt_weights_read(opened.value, len(fixture), None, 0) == 0
    assert bridge.rt_weights_read(opened.value, len(fixture), None, 1) == errno.EINVAL
    assert bridge.rt_weights_read(opened.value, 2**64-1, None, 0) == errno.EINVAL
finally:
    bridge.rt_weights_drop(opened.value)
print("1,000 deterministic range reads, sealed input, descriptor lifetime and negative controls passed")
