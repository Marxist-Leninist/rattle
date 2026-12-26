/* shim2.c - lets Python fill arrays with the results of the built library (dlopen of the given f16conv.so). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
typedef uint64_t (*conv_fn)(uint64_t);
static conv_fn fw, fn, fr;
int shim_open(const char *path) {
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return 1;
    fw = (conv_fn)dlsym(h, "f16_widen"); fn = (conv_fn)dlsym(h, "f16_narrow"); fr = (conv_fn)dlsym(h, "f16_roundtrip");
    return !(fw && fn && fr);
}
/* each returns how many results had a bit set above the stored width */
uint64_t shim_narrow(uint64_t start, uint64_t n, uint16_t *out) { uint64_t hi = 0; for (uint64_t i = 0; i < n; i++) { uint64_t r = fn(start + i); out[i] = (uint16_t)r; hi += (r >> 16) != 0; } return hi; }
uint64_t shim_narrow_list(const uint32_t *xs, uint64_t n, uint16_t *out) { uint64_t hi = 0; for (uint64_t i = 0; i < n; i++) { uint64_t r = fn((uint64_t)xs[i]); out[i] = (uint16_t)r; hi += (r >> 16) != 0; } return hi; }
uint64_t shim_roundtrip(uint64_t start, uint64_t n, uint16_t *out) { uint64_t hi = 0; for (uint64_t i = 0; i < n; i++) { uint64_t r = fr(start + i); out[i] = (uint16_t)r; hi += (r >> 16) != 0; } return hi; }
uint64_t shim_widen(uint64_t start, uint64_t n, uint32_t *out) { uint64_t hi = 0; for (uint64_t i = 0; i < n; i++) { uint64_t r = fw(start + i); out[i] = (uint32_t)r; hi += (r >> 32) != 0; } return hi; }
