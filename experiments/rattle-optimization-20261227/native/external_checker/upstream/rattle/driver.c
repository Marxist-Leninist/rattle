/* driver.c -- runs the proved cubincheck library on cubin files and prints one JSON line per file, in the
 * oracle's format: {"file": PATH, "code": int, "facts": {...}} (facts = {} unless code = 0; inside facts the keys
 * are sorted as the oracle's are: abi, fact_index, kernels, n_kernels; fact names as in SPEC.md section 11).
 *
 *   cc -O2 -Wall -Wextra -o driver driver.c -ldl        (needs forms_names.h, generated from SPEC.md 10.3)
 *   ./driver LIB.so FILE...        one line per file; PATH is printed exactly as given on the command line
 *   ./driver LIB.so --stream       reads records (int64 len, uint32 n, n bytes) from stdin, prints the code of each
 *
 * Each file is read into one static, zero-filled 65536-byte buffer (cleared before every file). The library is
 * called with len = the file's true length; a file longer than 65536 bytes is passed with its true length, so the
 * size check (code 1) fires, and only its first 65536 bytes are in the buffer.
 * Every fact is read through cubin_fact (which = 65536 * kernel + index); nothing is computed here.
 */
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "forms_names.h"

typedef int64_t (*check_fn)(const uint8_t *, int64_t);
typedef int64_t (*fact_fn)(const uint8_t *, int64_t, int64_t);

static uint8_t buf[65536];
static check_fn cubin_check;
static fact_fn cubin_fact;
static int64_t cur_len;

static int64_t F(int64_t k, int64_t i) { return cubin_fact(buf, cur_len, k * 65536 + i); }

static void json_str(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') {
            putchar('\\');
            putchar(*p);
        } else if (*p < 0x20 || *p >= 0x7f) {
            printf("\\u%04x", *p);
        } else {
            putchar(*p);
        }
    }
    putchar('"');
}

/* reads FILE into buf; returns its true length, or -1 */
static int64_t load(const char *path) {
    memset(buf, 0, sizeof buf);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int64_t total = 0;
    for (;;) {
        uint8_t tmp[4096];
        size_t n = fread(tmp, 1, sizeof tmp, f);
        if (n == 0) break;
        if (total < 65536) {
            size_t room = (size_t)(65536 - total);
            memcpy(buf + total, tmp, n < room ? n : room);
        }
        total += (int64_t)n;
    }
    int err = ferror(f);
    fclose(f);
    return err ? -1 : total;
}

static void print_list(int64_t k, int64_t base, int64_t count) {
    putchar('[');
    for (int64_t e = 0; e < count; e++) printf("%s%" PRId64, e ? ", " : "", F(k, base + e));
    putchar(']');
}

static void print_pairs(int64_t k, int64_t base1, int64_t base2, int64_t count) {
    putchar('[');
    for (int64_t e = 0; e < count; e++) printf("%s[%" PRId64 ", %" PRId64 "]", e ? ", " : "", F(k, base1 + e), F(k, base2 + e));
    putchar(']');
}

static int by_name(const void *a, const void *b) { return strcmp(FORM_NAME[*(const int *)a], FORM_NAME[*(const int *)b]); }

static void print_kernel(int64_t k) {
    printf("{\"bar_ids_used\": ");
    print_list(k, 8192, F(k, 7));
    printf(", \"barrier_count\": %" PRId64, F(k, 8));
    printf(", \"cbank_offsets_read\": ");
    print_pairs(k, 12288, 16384, F(k, 12));
    printf(", \"cuda_api_version\": %" PRId64, F(k, 20));
    printf(", \"exit_offsets\": ");
    print_list(k, 4096, F(k, 6));
    printf(", \"frame_size\": %" PRId64, F(k, 11));
    int64_t nl = F(k, 2);
    int64_t m = nl < 4096 ? nl : 4096;
    char name[4097];
    for (int64_t e = 0; e < m; e++) name[e] = (char)F(k, 24576 + e);
    name[m] = 0;
    printf(", \"kernel\": ");
    json_str(name);
    printf(", \"max_reg_used\": %" PRId64, F(k, 4));
    printf(", \"min_stack_size\": %" PRId64, F(k, 15));
    printf(", \"n_instructions\": %" PRId64, F(k, 5));
    printf(", \"n_internal_functions\": %" PRId64, F(k, 21));
    int nf = (int)F(k, 13);
    if (nf != 118) {
        fprintf(stderr, "n_forms %d is not 118\n", nf);
        exit(3);
    }
    int order[118];
    for (int f = 0; f < 118; f++) order[f] = f;
    qsort(order, 118, sizeof order[0], by_name);
    printf(", \"opcode_histogram\": {");
    int first = 1;
    for (int j = 0; j < 118; j++) {
        int64_t c = F(k, 20480 + order[j]);
        if (!c) continue;
        printf("%s", first ? "" : ", ");
        json_str(FORM_NAME[order[j]]);
        printf(": %" PRId64, c);
        first = 0;
    }
    printf("}, \"param_size\": %" PRId64, F(k, 9));
    printf(", \"params\": ");
    print_pairs(k, 28672, 32768, F(k, 14));
    printf(", \"regcount\": %" PRId64, F(k, 3));
    printf(", \"reqntid\": [%" PRId64 ", %" PRId64 ", %" PRId64 "]", F(k, 16), F(k, 17), F(k, 18));
    printf(", \"section_index\": %" PRId64, F(k, 1));
    printf(", \"shared_size\": %" PRId64, F(k, 10));
    printf(", \"text_size\": %" PRId64 "}", F(k, 22));
}

/* fact_index: every index that SPEC 11 defines (scalars 0..22 and every list element), keys sorted as strings */
typedef struct {
    char key[24];
    int64_t value;
} entry;

static int by_key(const void *a, const void *b) { return strcmp(((const entry *)a)->key, ((const entry *)b)->key); }

static entry *idx;
static size_t nidx, capidx;

static void add(int64_t k, int64_t i) {
    if (nidx == capidx) {
        capidx = capidx ? 2 * capidx : 1024;
        idx = realloc(idx, capidx * sizeof *idx);
        if (!idx) exit(4);
    }
    snprintf(idx[nidx].key, sizeof idx[nidx].key, "%" PRId64, k * 65536 + i);
    idx[nidx].value = F(k, i);
    nidx++;
}

static void print_fact_index(int64_t nk) {
    nidx = 0;
    for (int64_t k = 0; k < nk; k++) {
        for (int i = 0; i <= 22; i++) add(k, i);
        int64_t lists[8][2] = {{4096, F(k, 6)}, {8192, F(k, 7)}, {12288, F(k, 12)}, {16384, F(k, 12)},
                               {20480, F(k, 13)}, {24576, F(k, 2)}, {28672, F(k, 14)}, {32768, F(k, 14)}};
        for (int l = 0; l < 8; l++)
            for (int64_t e = 0; e < lists[l][1] && e < 4096; e++) add(k, lists[l][0] + e);
    }
    qsort(idx, nidx, sizeof *idx, by_key);
    putchar('{');
    for (size_t j = 0; j < nidx; j++) printf("%s\"%s\": %" PRId64, j ? ", " : "", idx[j].key, idx[j].value);
    putchar('}');
}

static void print_facts(void) {
    int64_t nk = F(0, 0);
    printf("{\"abi\": %" PRId64 ", \"fact_index\": ", F(0, 19));
    print_fact_index(nk);
    printf(", \"kernels\": [");
    for (int64_t k = 0; k < nk; k++) {
        if (k) printf(", ");
        print_kernel(k);
    }
    printf("], \"n_kernels\": %" PRId64 "}", nk);
}

static int stream(void) {
    for (;;) {
        int64_t len;
        uint32_t n;
        if (fread(&len, sizeof len, 1, stdin) != 1) return 0;
        if (fread(&n, sizeof n, 1, stdin) != 1 || n > 65536) return 2;
        memset(buf, 0, sizeof buf);
        if (n && fread(buf, 1, n, stdin) != n) return 2;
        printf("%" PRId64 "\n", cubin_check(buf, len));
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s LIB.so FILE... | --stream\n", argv[0]);
        return 2;
    }
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    cubin_check = (check_fn)dlsym(h, "cubin_check");
    cubin_fact = (fact_fn)dlsym(h, "cubin_fact");
    if (!cubin_check || !cubin_fact) {
        fprintf(stderr, "dlsym: %s\n", dlerror());
        return 2;
    }
    if (!strcmp(argv[2], "--stream")) return stream();
    for (int a = 2; a < argc; a++) {
        cur_len = load(argv[a]);
        if (cur_len < 0) {
            fprintf(stderr, "%s: %s\n", argv[a], strerror(errno));
            return 2;
        }
        int64_t code = cubin_check(buf, cur_len);
        int64_t again = cubin_fact(buf, cur_len, 65535);
        if (again != code) {
            fprintf(stderr, "%s: cubin_check %" PRId64 " but cubin_fact(65535) %" PRId64 "\n", argv[a], code, again);
            return 3;
        }
        printf("{\"file\": ");
        json_str(argv[a]);
        printf(", \"code\": %" PRId64 ", \"facts\": ", code);
        if (code == 0) print_facts();
        else printf("{}");
        printf("}\n");
    }
    return 0;
}
