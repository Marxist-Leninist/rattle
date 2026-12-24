#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef uint64_t (*chk_fn)(const uint32_t*, size_t);
typedef int64_t (*fill_fn)(float*, size_t, uint64_t);
typedef int64_t (*fused_fn)(const float*, size_t, const float*, size_t, float*, size_t, float*, size_t, uint64_t, uint64_t, float);
typedef int64_t (*mat_fn)(const float*, size_t, float*, size_t, float*, size_t);

typedef struct {
    uint64_t rchar, wchar, read_bytes, write_bytes;
} ProcIO;

typedef struct {
    uint64_t read_sectors, write_sectors;
} BlkStat;

static ProcIO read_proc_io(void) {
    ProcIO io = {0, 0, 0, 0};
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return io;
    char key[64];
    uint64_t val = 0;
    while (fscanf(f, "%63s %lu", key, &val) == 2) {
        if (strcmp(key, "rchar:") == 0) io.rchar = val;
        else if (strcmp(key, "wchar:") == 0) io.wchar = val;
        else if (strcmp(key, "read_bytes:") == 0) io.read_bytes = val;
        else if (strcmp(key, "write_bytes:") == 0) io.write_bytes = val;
    }
    fclose(f);
    return io;
}

static void read_vm_kib(uint64_t *vm_hwm, uint64_t *vm_rss) {
    *vm_hwm = 0; *vm_rss = 0;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) sscanf(line + 6, "%lu", vm_hwm);
        else if (strncmp(line, "VmRSS:", 6) == 0) sscanf(line + 6, "%lu", vm_rss);
    }
    fclose(f);
}

static BlkStat read_blk_stat(const char *dev) {
    BlkStat bs = {0, 0};
    char path[128];
    snprintf(path, sizeof(path), "/sys/block/%s/stat", dev);
    FILE *f = fopen(path, "r");
    if (!f) return bs;
    uint64_t f1, f2, f3, f4, f5, f6, f7;
    if (fscanf(f, "%lu %lu %lu %lu %lu %lu %lu", &f1, &f2, &f3, &f4, &f5, &f6, &f7) == 7) {
        bs.read_sectors = f3;
        bs.write_sectors = f7;
    }
    fclose(f);
    return bs;
}

static uint64_t count_pagecache_bytes(int fd, size_t len) {
    if (fd < 0 || len == 0) return 0;
    void *map = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) return 0;
    size_t pages = (len + 4095) / 4096;
    unsigned char *vec = calloc(pages, 1);
    uint64_t res = 0;
    if (vec && mincore(map, len, vec) == 0) {
        for (size_t i = 0; i < pages; i++) {
            if (vec[i] & 1) res += 4096;
        }
    }
    free(vec);
    munmap(map, len);
    return res;
}

static void pwrite_all(int fd, const void *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, (const char*)buf + done, len - done, off + (off_t)done);
        if (w <= 0) { perror("pwrite"); exit(11); }
        done += (size_t)w;
    }
}

static void pread_all(int fd, void *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, (char*)buf + done, len - done, off + (off_t)done);
        if (r <= 0) { perror("pread"); exit(12); }
        done += (size_t)r;
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <so_path> <mode> <spill_file> <blkdev> <segments>\n", argv[0]);
        return 2;
    }
    const char *so_path = argv[1];
    const char *mode = argv[2];
    const char *spill_file = argv[3];
    const char *blkdev = argv[4];
    uint64_t segs = (uint64_t)strtoull(argv[5], NULL, 10);

    // Each segment = 256 rows x 32,768 FF (real 906B FF width) x 4B = 32 MiB exact (page-aligned)
    const uint64_t ROWS = 256;
    const uint64_t FF = 32768;
    const size_t ELEMS = (size_t)(ROWS * FF);
    const size_t SEG_BYTES = ELEMS * sizeof(float); // 33,554,432 bytes = 32 MiB

    void *h = dlopen(so_path, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    chk_fn fn_chk = dlsym(h, "rattle_words_checksum");
    fill_fn fn_fill = dlsym(h, "rattle_fill_activation_segment");
    fused_fn fn_fused = dlsym(h, "rattle_fused_relu2_rmsnorm_segment");
    mat_fn fn_mat = dlsym(h, "rattle_materialize_relu_sq");
    if (!fn_chk || !fn_fill || !fn_fused || !fn_mat) return 4;

    float *g = NULL, *y = NULL, *inv = NULL;
    if (posix_memalign((void**)&g, 4096, FF * sizeof(float)) != 0) return 5;
    if (posix_memalign((void**)&y, 4096, SEG_BYTES) != 0) return 5;
    if (posix_memalign((void**)&inv, 4096, ROWS * sizeof(float)) != 0) return 5;
    for (uint64_t j = 0; j < FF; j++) g[j] = 1.0f + (float)(j % 17) * 0.02f;

    ProcIO io0 = read_proc_io();
    BlkStat bs0 = read_blk_stat(blkdev);
    double t0 = now_ms();

    uint64_t total_input_chk = 0;
    uint64_t total_output_chk = 0;
    uint64_t pc_after_write = 0;
    uint64_t pc_after_evict = 0;
    uint64_t pc_after_read = 0;
    double write_ms = 0.0, read_ms = 0.0, compute_ms = 0.0;

    if (strcmp(mode, "ram_materialized") == 0) {
        // Hold all segments + unfused intermediates in process RAM (0 disk)
        float **kept_u = calloc(segs, sizeof(float*));
        float **kept_r = calloc(segs, sizeof(float*));
        float **kept_s = calloc(segs, sizeof(float*));
        double tw0 = now_ms();
        for (uint64_t s = 0; s < segs; s++) {
            if (posix_memalign((void**)&kept_u[s], 4096, SEG_BYTES) != 0) return 6;
            if (posix_memalign((void**)&kept_r[s], 4096, SEG_BYTES) != 0) return 6;
            if (posix_memalign((void**)&kept_s[s], 4096, SEG_BYTES) != 0) return 6;
            fn_fill(kept_u[s], ELEMS, s);
            fn_mat(kept_u[s], ELEMS, kept_r[s], ELEMS, kept_s[s], ELEMS);
            total_input_chk ^= fn_chk((const uint32_t*)kept_u[s], ELEMS);
        }
        write_ms = now_ms() - tw0;
        double tr0 = now_ms();
        for (int64_t s = (int64_t)segs - 1; s >= 0; s--) {
            double tc0 = now_ms();
            fn_fused(kept_u[s], ELEMS, g, FF, y, ELEMS, inv, ROWS, ROWS, FF, 1e-6f);
            total_output_chk ^= fn_chk((const uint32_t*)y, ELEMS);
            compute_ms += now_ms() - tc0;
        }
        read_ms = (now_ms() - tr0) - compute_ms;
        for (uint64_t s = 0; s < segs; s++) { free(kept_u[s]); free(kept_r[s]); free(kept_s[s]); }
        free(kept_u); free(kept_r); free(kept_s);
    } else {
        int use_direct = (strncmp(mode, "disk_odirect", 12) == 0);
        int use_fadvise = (strcmp(mode, "disk_fadvise_cold") == 0);
        int unfused_3x = (strcmp(mode, "disk_odirect_unfused_3x") == 0);
        int flags = O_RDWR | O_CREAT | O_TRUNC | (use_direct ? O_DIRECT : 0);
        int fd = open(spill_file, flags, 0600);
        if (fd < 0) { perror("open"); return 7; }

        float *stage_u = NULL, *stage_r = NULL, *stage_s = NULL;
        if (posix_memalign((void**)&stage_u, 4096, SEG_BYTES) != 0) return 8;
        if (unfused_3x) {
            if (posix_memalign((void**)&stage_r, 4096, SEG_BYTES) != 0) return 8;
            if (posix_memalign((void**)&stage_s, 4096, SEG_BYTES) != 0) return 8;
        }

        size_t stride = unfused_3x ? (3 * SEG_BYTES) : SEG_BYTES;
        size_t total_file_bytes = (size_t)segs * stride;

        double tw0 = now_ms();
        for (uint64_t s = 0; s < segs; s++) {
            fn_fill(stage_u, ELEMS, s);
            total_input_chk ^= fn_chk((const uint32_t*)stage_u, ELEMS);
            off_t off = (off_t)(s * stride);
            pwrite_all(fd, stage_u, SEG_BYTES, off);
            if (unfused_3x) {
                fn_mat(stage_u, ELEMS, stage_r, ELEMS, stage_s, ELEMS);
                pwrite_all(fd, stage_r, SEG_BYTES, off + (off_t)SEG_BYTES);
                pwrite_all(fd, stage_s, SEG_BYTES, off + (off_t)(2 * SEG_BYTES));
            }
        }
        if (use_fadvise || use_direct) {
            if (fdatasync(fd) != 0) { perror("fdatasync"); return 9; }
        }
        write_ms = now_ms() - tw0;
        pc_after_write = count_pagecache_bytes(fd, total_file_bytes);

        if (use_fadvise) {
            if (posix_fadvise(fd, 0, (off_t)total_file_bytes, POSIX_FADV_DONTNEED) != 0) return 10;
        }
        pc_after_evict = count_pagecache_bytes(fd, total_file_bytes);

        // Reverse-order readback (exact backward-pass activation consumption order!)
        uint64_t rb_chk = 0;
        double tr0 = now_ms();
        for (int64_t s = (int64_t)segs - 1; s >= 0; s--) {
            off_t off = (off_t)((size_t)s * stride);
            pread_all(fd, stage_u, SEG_BYTES, off);
            if (unfused_3x) {
                pread_all(fd, stage_r, SEG_BYTES, off + (off_t)SEG_BYTES);
                pread_all(fd, stage_s, SEG_BYTES, off + (off_t)(2 * SEG_BYTES));
            }
            rb_chk ^= fn_chk((const uint32_t*)stage_u, ELEMS);
            double tc0 = now_ms();
            fn_fused(stage_u, ELEMS, g, FF, y, ELEMS, inv, ROWS, ROWS, FF, 1e-6f);
            total_output_chk ^= fn_chk((const uint32_t*)y, ELEMS);
            compute_ms += now_ms() - tc0;
        }
        read_ms = (now_ms() - tr0) - compute_ms;
        if (rb_chk != total_input_chk) {
            fprintf(stderr, "READBACK CORRUPTION: %016lx != %016lx\n", rb_chk, total_input_chk);
            unlink(spill_file);
            return 13;
        }
        if (use_fadvise) {
            posix_fadvise(fd, 0, (off_t)total_file_bytes, POSIX_FADV_DONTNEED);
        }
        pc_after_read = count_pagecache_bytes(fd, total_file_bytes);

        close(fd);
        unlink(spill_file);
        free(stage_u);
        if (unfused_3x) { free(stage_r); free(stage_s); }
    }

    double total_ms = now_ms() - t0;
    ProcIO io1 = read_proc_io();
    BlkStat bs1 = read_blk_stat(blkdev);
    uint64_t vm_hwm_kib = 0, vm_rss_kib = 0;
    read_vm_kib(&vm_hwm_kib, &vm_rss_kib);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);

    uint64_t d_rchar = io1.rchar - io0.rchar;
    uint64_t d_wchar = io1.wchar - io0.wchar;
    uint64_t d_rbytes = io1.read_bytes - io0.read_bytes;
    uint64_t d_wbytes = io1.write_bytes - io0.write_bytes;
    uint64_t blk_rbytes = (bs1.read_sectors - bs0.read_sectors) * 512ULL;
    uint64_t blk_wbytes = (bs1.write_sectors - bs0.write_sectors) * 512ULL;

    printf("{"
           "\"mode\":\"%s\","
           "\"segments\":%lu,"
           "\"seg_mib\":32,"
           "\"payload_mib\":%lu,"
           "\"input_chk\":\"%016lx\","
           "\"output_chk\":\"%016lx\","
           "\"total_ms\":%.2f,"
           "\"write_ms\":%.2f,"
           "\"read_ms\":%.2f,"
           "\"compute_ms\":%.2f,"
           "\"vm_hwm_mib\":%.2f,"
           "\"ru_maxrss_mib\":%.2f,"
           "\"pagecache_after_write_mib\":%.2f,"
           "\"pagecache_after_evict_mib\":%.2f,"
           "\"pagecache_after_read_mib\":%.2f,"
           "\"true_peak_phys_ram_mib\":%.2f,"
           "\"proc_rchar_mib\":%.2f,"
           "\"proc_wchar_mib\":%.2f,"
           "\"proc_read_bytes_mib\":%.2f,"
           "\"proc_write_bytes_mib\":%.2f,"
           "\"blkdev_read_mib\":%.2f,"
           "\"blkdev_write_mib\":%.2f,"
           "\"ru_inblock\":%ld,"
           "\"ru_oublock\":%ld"
           "}\n",
           mode, segs, segs * 32UL, total_input_chk, total_output_chk,
           total_ms, write_ms, read_ms, compute_ms,
           (double)vm_hwm_kib / 1024.0, (double)ru.ru_maxrss / 1024.0,
           (double)pc_after_write / (1024.0 * 1024.0),
           (double)pc_after_evict / (1024.0 * 1024.0),
           (double)pc_after_read / (1024.0 * 1024.0),
           (double)vm_hwm_kib / 1024.0 + (double)(pc_after_evict > pc_after_read ? pc_after_evict : pc_after_read) / (1024.0 * 1024.0),
           (double)d_rchar / (1024.0 * 1024.0), (double)d_wchar / (1024.0 * 1024.0),
           (double)d_rbytes / (1024.0 * 1024.0), (double)d_wbytes / (1024.0 * 1024.0),
           (double)blk_rbytes / (1024.0 * 1024.0), (double)blk_wbytes / (1024.0 * 1024.0),
           ru.ru_inblock, ru.ru_oublock);
    free(g); free(y); free(inv);
    return 0;
}
