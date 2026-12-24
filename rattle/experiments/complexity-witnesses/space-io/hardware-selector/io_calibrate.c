#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t read_status_kib(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t val = 0;
    size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            sscanf(line + klen, "%lu", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static void read_proc_io(uint64_t *rbytes, uint64_t *wbytes) {
    *rbytes = 0;
    *wbytes = 0;
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "read_bytes:", 11) == 0) sscanf(line + 11, "%lu", rbytes);
        if (strncmp(line, "write_bytes:", 12) == 0) sscanf(line + 12, "%lu", wbytes);
    }
    fclose(f);
}

// Branchless packed-sign4 -> BF16 expansion (exact match to Rattle fast_sign_bf16 / pack16)
static void expand_bf16_branchless(const uint8_t *src, size_t n, uint32_t *dst) {
    for (size_t i = 0; i < n; i++) {
        uint32_t b = src[i];
        uint32_t lo_bit = (b >> 3) & 1u;
        uint32_t hi_bit = (b >> 7) & 1u;
        uint32_t lo = 49024u - lo_bit * 32768u;
        uint32_t hi = 49024u - hi_bit * 32768u;
        dst[i] = lo | (hi << 16);
    }
}

static ssize_t pread_all(int fd, void *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, (uint8_t *)buf + done, len - done, off + (off_t)done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return (ssize_t)done;
}

static ssize_t pwrite_all(int fd, const void *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, (const uint8_t *)buf + done, len - done, off + (off_t)done);
        if (w <= 0) return -1;
        done += (size_t)w;
    }
    return (ssize_t)done;
}

// Double-buffered overlapped pipeline (reader+compute slot vs writer slot)
typedef struct {
    int out_fd;
    uint32_t *out_bufs[2];
    size_t slot_len[2];
    off_t slot_off[2];
    int slot_ready[2];
    int done;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint64_t write_ns;
    uint64_t write_calls;
    int err;
} dbuf_state_t;

static void *writer_thread(void *arg) {
    dbuf_state_t *st = (dbuf_state_t *)arg;
    int cur = 0;
    for (;;) {
        pthread_mutex_lock(&st->mu);
        while (!st->slot_ready[cur] && !st->done) {
            pthread_cond_wait(&st->cv, &st->mu);
        }
        if (!st->slot_ready[cur] && st->done) {
            pthread_mutex_unlock(&st->mu);
            break;
        }
        size_t len = st->slot_len[cur];
        off_t off = st->slot_off[cur];
        pthread_mutex_unlock(&st->mu);

        uint64_t t0 = now_ns();
        if (pwrite_all(st->out_fd, st->out_bufs[cur], len, off) < 0) {
            st->err = errno;
        }
        uint64_t t1 = now_ns();
        st->write_ns += (t1 - t0);
        st->write_calls++;

        pthread_mutex_lock(&st->mu);
        st->slot_ready[cur] = 0;
        pthread_cond_broadcast(&st->cv);
        pthread_mutex_unlock(&st->mu);
        cur ^= 1;
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <mode:full|chunk|doublebuf> <block_bytes> <in_path> <out_path>\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    size_t block = (size_t)strtoull(argv[2], NULL, 10);
    const char *in_path = argv[3];
    const char *out_path = argv[4];

    uint64_t io_r0 = 0, io_w0 = 0, io_r1 = 0, io_w1 = 0;
    read_proc_io(&io_r0, &io_w0);
    uint64_t wall_t0 = now_ns();

    int in_fd = open(in_path, O_RDONLY | O_DIRECT);
    if (in_fd < 0) { perror("open in O_DIRECT"); return 3; }
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) { perror("fstat"); return 4; }
    size_t total_in = (size_t)st_in.st_size;
    if (strcmp(mode, "full") == 0) block = total_in;
    if (block == 0 || (block % 4096) != 0 || (total_in % block) != 0) {
        fprintf(stderr, "invalid block=%zu for total_in=%zu\n", block, total_in);
        return 5;
    }

    int out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (out_fd < 0) { perror("open out O_DIRECT"); return 6; }

    uint64_t read_ns = 0, compute_ns = 0, write_ns = 0, sync_ns = 0;
    uint64_t read_calls = 0, write_calls = 0;
    size_t chunks = total_in / block;

    if (strcmp(mode, "doublebuf") == 0) {
        uint8_t *in_buf = NULL;
        uint32_t *out_buf0 = NULL, *out_buf1 = NULL;
        if (posix_memalign((void **)&in_buf, 4096, block) != 0 ||
            posix_memalign((void **)&out_buf0, 4096, block * 4) != 0 ||
            posix_memalign((void **)&out_buf1, 4096, block * 4) != 0) {
            perror("posix_memalign"); return 7;
        }
        dbuf_state_t db;
        memset(&db, 0, sizeof(db));
        db.out_fd = out_fd;
        db.out_bufs[0] = out_buf0;
        db.out_bufs[1] = out_buf1;
        pthread_mutex_init(&db.mu, NULL);
        pthread_cond_init(&db.cv, NULL);
        pthread_t th;
        pthread_create(&th, NULL, writer_thread, &db);

        for (size_t c = 0; c < chunks; c++) {
            int slot = (int)(c & 1);
            off_t in_off = (off_t)(c * block);
            uint64_t t0 = now_ns();
            if (pread_all(in_fd, in_buf, block, in_off) < 0) { perror("pread"); return 8; }
            uint64_t t1 = now_ns();
            read_ns += (t1 - t0);
            read_calls++;

            pthread_mutex_lock(&db.mu);
            while (db.slot_ready[slot]) pthread_cond_wait(&db.cv, &db.mu);
            pthread_mutex_unlock(&db.mu);

            uint64_t c0 = now_ns();
            expand_bf16_branchless(in_buf, block, db.out_bufs[slot]);
            uint64_t c1 = now_ns();
            compute_ns += (c1 - c0);

            pthread_mutex_lock(&db.mu);
            db.slot_len[slot] = block * 4;
            db.slot_off[slot] = (off_t)(c * block * 4);
            db.slot_ready[slot] = 1;
            pthread_cond_broadcast(&db.cv);
            pthread_mutex_unlock(&db.mu);
        }
        pthread_mutex_lock(&db.mu);
        db.done = 1;
        pthread_cond_broadcast(&db.cv);
        pthread_mutex_unlock(&db.mu);
        pthread_join(th, NULL);
        if (db.err) { fprintf(stderr, "writer err %d\n", db.err); return 9; }
        write_ns = db.write_ns;
        write_calls = db.write_calls;
        free(in_buf); free(out_buf0); free(out_buf1);
    } else {
        uint8_t *in_buf = NULL;
        uint32_t *out_buf = NULL;
        if (posix_memalign((void **)&in_buf, 4096, block) != 0 ||
            posix_memalign((void **)&out_buf, 4096, block * 4) != 0) {
            perror("posix_memalign"); return 7;
        }
        for (size_t c = 0; c < chunks; c++) {
            off_t in_off = (off_t)(c * block);
            off_t out_off = (off_t)(c * block * 4);
            uint64_t t0 = now_ns();
            if (pread_all(in_fd, in_buf, block, in_off) < 0) { perror("pread"); return 8; }
            uint64_t t1 = now_ns();
            expand_bf16_branchless(in_buf, block, out_buf);
            uint64_t t2 = now_ns();
            if (pwrite_all(out_fd, out_buf, block * 4, out_off) < 0) { perror("pwrite"); return 9; }
            uint64_t t3 = now_ns();
            read_ns += (t1 - t0);
            compute_ns += (t2 - t1);
            write_ns += (t3 - t2);
            read_calls++;
            write_calls++;
        }
        free(in_buf); free(out_buf);
    }

    uint64_t s0 = now_ns();
    if (fsync(out_fd) != 0) { perror("fsync"); return 10; }
    uint64_t s1 = now_ns();
    sync_ns = s1 - s0;
    close(in_fd);
    close(out_fd);

    uint64_t wall_t1 = now_ns();
    read_proc_io(&io_r1, &io_w1);
    uint64_t vmhwm_kib = read_status_kib("VmHWM:");

    printf("{\"mode\":\"%s\",\"block_bytes\":%zu,\"input_bytes\":%zu,\"output_bytes\":%zu,"
           "\"wall_us\":%lu,\"read_us\":%lu,\"compute_us\":%lu,\"write_us\":%lu,\"sync_us\":%lu,"
           "\"read_calls\":%lu,\"write_calls\":%lu,\"vmhwm_kib\":%lu,"
           "\"io_read_bytes\":%lu,\"io_write_bytes\":%lu}\n",
           mode, block, total_in, total_in * 4,
           (wall_t1 - wall_t0) / 1000,
           read_ns / 1000, compute_ns / 1000, write_ns / 1000, sync_ns / 1000,
           read_calls, write_calls, vmhwm_kib,
           (io_r1 >= io_r0) ? (io_r1 - io_r0) : 0,
           (io_w1 >= io_w0) ? (io_w1 - io_w0) : 0);
    return 0;
}
