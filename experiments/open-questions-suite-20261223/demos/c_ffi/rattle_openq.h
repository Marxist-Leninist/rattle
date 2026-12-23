#ifndef RATTLE_OPENQ_H
#define RATTLE_OPENQ_H
#include <stdint.h>
uint64_t rattle_oq_effect_subsumes(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
uint64_t rattle_oq_ct_select_u64(uint64_t cond_bit, uint64_t a, uint64_t b);
uint64_t rattle_oq_quorum_safe(uint64_t n, uint64_t q1, uint64_t q2, uint64_t f, uint64_t is_bft);
uint64_t rattle_oq_interop_slice_valid(uint64_t ptr, uint64_t off, uint64_t len, uint64_t cap, uint64_t align);
uint64_t rattle_oq_kernel_page_wx_valid(uint64_t va, uint64_t pa, uint64_t sz, uint64_t maxp, uint64_t w, uint64_t x, uint64_t ring);
uint64_t rattle_oq_verdict_cache_valid(uint64_t s, uint64_t l, uint64_t a, uint64_t c, uint64_t t);
#endif
