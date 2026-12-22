// SPDX-License-Identifier: Apache-2.0
#include "bridge.h"
#include "../sealed-snapshot/abi.h"
#include <errno.h>
#include <string.h>

enum { MAX_ELEMENTS = 4194304, CHUNK_WORDS = 4096 };
// The C caller owns a valid path and storage for exactly 'elements' uint16_t.
// A failed call invalidates the whole output. No paths or handles are retained.
int32_t rt_bf16_read_v1(const uint8_t *path, size_t path_bytes, uint64_t byte_offset,
                        uint16_t *out, size_t elements) {
    if (!path || (elements && !out)) return EINVAL;
    if (elements > MAX_ELEMENTS) return EFBIG;
    const size_t bytes = elements * sizeof(uint32_t);
    if (!rt_bf16_range_v1(INT64_MAX, byte_offset, bytes)) return ERANGE;
    uintptr_t handle = 0;
    size_t size = 0;
    int err = rt_snapshot_open_region(path, path_bytes, byte_offset, bytes, &handle, &size);
    if (err) return err;
    if (size != bytes) { err = EIO; goto done; }
    for (size_t i = 0; i < elements; ) {
        uint32_t block[CHUNK_WORDS];
        const size_t n = elements - i > CHUNK_WORDS ? CHUNK_WORDS : elements - i;
        err = rt_snapshot_copy(handle, i * sizeof *block, (uint8_t *)block, n * sizeof *block);
        if (err) goto done;
        size_t j = 0;
        for (; j + 1 < n; j += 2) {
            uint32_t result = rt_bf16_pair_v1(block[j], block[j+1]);
            memcpy(out + i + j, &result, sizeof result);
        }
        if (j < n) out[i+j] = (uint16_t)rt_bf16_pair_v1(block[j],0);
        i += n;
    }
done:
    rt_snapshot_close(handle);
    return err;
}
