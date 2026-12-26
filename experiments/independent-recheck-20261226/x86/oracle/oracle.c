// oracle.c -- independent native differential oracle (written by the verifier).
// One real instruction (ADD/ADC/SUB/SBB/MOV, 8/16/32/64 bit, low and high-byte registers) is executed by an
// assembly trampoline that first loads all 15 general registers (every one except RSP) and RFLAGS, and afterwards
// stores all 15 registers and RFLAGS (pushfq).  Each execution is compared with
//   (M) my own carry-chain model plus my own statement of the register-alias rule,
//   (C) a transcription of the published C spec() from differential.c (commit 683171ed),
//   (T) C transcriptions of the 21 published Rattle functions (commit 68579107),
//   (L) optionally the C-ABI exports of shared libraries built from the published Rattle source.
// Build: gcc -std=gnu11 -O2 -mno-red-zone -Wall -Wextra oracle.c -o oracle -ldl
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <dlfcn.h>

enum { CF = 0x001, PF = 0x004, AF = 0x010, ZF = 0x040, SF = 0x080, OF = 0x800, FM = 0x8D5, LOW12 = 0xFFF };
enum { RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };
enum { ADD, ADC, SUB, SBB, MOV };
static const char *opname[] = { "ADD", "ADC", "SUB", "SBB", "MOV" };

typedef struct { uint64_t r[16]; uint64_t fin, fout; } St;   /* r[RSP] is never loaded or stored */
void run_stub(St *s, void (*stub)(void));

__asm__(
".pushsection .text\n"
".globl run_stub\n"
".type run_stub,@function\n"
"run_stub:\n"
"  pushq %rbx\n  pushq %rbp\n  pushq %r12\n  pushq %r13\n  pushq %r14\n  pushq %r15\n"
"  pushq %rdi\n"                /* state pointer */
"  pushq %rsi\n"                /* stub address  */
"  pushq 128(%rdi)\n"
"  popfq\n"                     /* RFLAGS := fin */
"  movq 0(%rdi), %rax\n  movq 8(%rdi), %rcx\n  movq 16(%rdi), %rdx\n  movq 24(%rdi), %rbx\n"
"  movq 40(%rdi), %rbp\n  movq 48(%rdi), %rsi\n"
"  movq 64(%rdi), %r8\n  movq 72(%rdi), %r9\n  movq 80(%rdi), %r10\n  movq 88(%rdi), %r11\n"
"  movq 96(%rdi), %r12\n  movq 104(%rdi), %r13\n  movq 112(%rdi), %r14\n  movq 120(%rdi), %r15\n"
"  movq 56(%rdi), %rdi\n"
"  call *(%rsp)\n"              /* the instruction under test, then ret */
"  pushfq\n"                    /* RFLAGS after the instruction */
"  pushq %rdi\n"
"  movq 24(%rsp), %rdi\n"
"  movq %rax, 0(%rdi)\n  movq %rcx, 8(%rdi)\n  movq %rdx, 16(%rdi)\n  movq %rbx, 24(%rdi)\n"
"  movq %rbp, 40(%rdi)\n  movq %rsi, 48(%rdi)\n"
"  movq %r8, 64(%rdi)\n  movq %r9, 72(%rdi)\n  movq %r10, 80(%rdi)\n  movq %r11, 88(%rdi)\n"
"  movq %r12, 96(%rdi)\n  movq %r13, 104(%rdi)\n  movq %r14, 112(%rdi)\n  movq %r15, 120(%rdi)\n"
"  popq %rax\n  movq %rax, 56(%rdi)\n"
"  popq %rax\n  movq %rax, 136(%rdi)\n"
"  addq $16, %rsp\n"
"  popq %r15\n  popq %r14\n  popq %r13\n  popq %r12\n  popq %rbp\n  popq %rbx\n"
"  ret\n"
".size run_stub, .-run_stub\n"
".popsection\n");

/* ---- instruction stubs: X(name, "insn", op, width, dst reg, dst is high byte, src reg, src is high byte) ---- */
#define ARITH4(X, tag, sfx, s, d, W, DR, DH, SR, SH) \
  X(add_##tag, "add" #sfx " %" #s ", %" #d, ADD, W, DR, DH, SR, SH) \
  X(adc_##tag, "adc" #sfx " %" #s ", %" #d, ADC, W, DR, DH, SR, SH) \
  X(sub_##tag, "sub" #sfx " %" #s ", %" #d, SUB, W, DR, DH, SR, SH) \
  X(sbb_##tag, "sbb" #sfx " %" #s ", %" #d, SBB, W, DR, DH, SR, SH)
#define FAMILY(X, t, d8, d16, d32, d64, s8, s16, s32, s64, DR, SR) \
  ARITH4(X, t##_8,  b, s8,  d8,  8,  DR, 0, SR, 0) \
  ARITH4(X, t##_16, w, s16, d16, 16, DR, 0, SR, 0) \
  ARITH4(X, t##_32, l, s32, d32, 32, DR, 0, SR, 0) \
  ARITH4(X, t##_64, q, s64, d64, 64, DR, 0, SR, 0) \
  X(mov_##t##_8,  "movb %" #s8  ", %" #d8,  MOV, 8,  DR, 0, SR, 0) \
  X(mov_##t##_16, "movw %" #s16 ", %" #d16, MOV, 16, DR, 0, SR, 0) \
  X(mov_##t##_32, "movl %" #s32 ", %" #d32, MOV, 32, DR, 0, SR, 0) \
  X(mov_##t##_64, "movq %" #s64 ", %" #d64, MOV, 64, DR, 0, SR, 0)
#define HIGH(X, t, s, d, DR, DH, SR, SH) \
  ARITH4(X, t, b, s, d, 8, DR, DH, SR, SH) \
  X(mov_##t, "movb %" #s ", %" #d, MOV, 8, DR, DH, SR, SH)
#define ALL(X) \
  FAMILY(X, a_c,     al, ax, eax, rax,       cl, cx, ecx, rcx,       RAX, RCX) \
  FAMILY(X, b_d,     bl, bx, ebx, rbx,       dl, dx, edx, rdx,       RBX, RDX) \
  FAMILY(X, si_di,   sil, si, esi, rsi,      dil, di, edi, rdi,      RSI, RDI) \
  FAMILY(X, r9_r10,  r9b, r9w, r9d, r9,      r10b, r10w, r10d, r10,  R9,  R10) \
  FAMILY(X, bp_r13,  bpl, bp, ebp, rbp,      r13b, r13w, r13d, r13,  RBP, R13) \
  FAMILY(X, r15_r8,  r15b, r15w, r15d, r15,  r8b, r8w, r8d, r8,      R15, R8) \
  FAMILY(X, a_a,     al, ax, eax, rax,       al, ax, eax, rax,       RAX, RAX) \
  FAMILY(X, r12_r12, r12b, r12w, r12d, r12,  r12b, r12w, r12d, r12,  R12, R12) \
  HIGH(X, ah_cl, cl, ah, RAX, 1, RCX, 0) \
  HIGH(X, al_ah, ah, al, RAX, 0, RAX, 1) \
  HIGH(X, ah_al, al, ah, RAX, 1, RAX, 0) \
  HIGH(X, ah_ah, ah, ah, RAX, 1, RAX, 1) \
  HIGH(X, bh_dh, dh, bh, RBX, 1, RDX, 1) \
  HIGH(X, ch_dl, dl, ch, RCX, 1, RDX, 0) \
  HIGH(X, dh_bl, bl, dh, RDX, 1, RBX, 0) \
  HIGH(X, bl_ch, ch, bl, RBX, 0, RCX, 1)
#define X_ASM(name, insn, OP, W, DR, DH, SR, SH) \
  __asm__(".pushsection .text\n.globl stub_" #name "\n.type stub_" #name ",@function\nstub_" #name ":\n  " insn "\n  ret\n.popsection\n");
#define X_DECL(name, insn, OP, W, DR, DH, SR, SH) extern void stub_##name(void);
#define X_TAB(name, insn, OP, W, DR, DH, SR, SH) { #name, insn, stub_##name, OP, W, DR, DH, SR, SH },
ALL(X_ASM)
ALL(X_DECL)
typedef struct { const char *name, *insn; void (*fn)(void); int op, w, dr, dh, sr, sh; } Stub;
static const Stub stubs[] = { ALL(X_TAB) };
enum { NSTUB = sizeof stubs / sizeof *stubs };

/* ---- RNG (xoshiro256**, splitmix64 seeding) ---- */
static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnd(void) {
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45); return r;
}
static void seed(uint64_t s) {
    for (int i = 0; i < 4; i++) { s += UINT64_C(0x9e3779b97f4a7c15); uint64_t z = s;
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9); z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb); rs[i] = z ^ (z >> 31); }
}

static int g_fault = 0;           /* 0 = none; >0 = a deliberately wrong rule, for the self-test of this harness */
static uint64_t g_ctx_root;

/* ---- (M) my model ---- */
static inline uint64_t fmask(int w) { return w == 64 ? ~UINT64_C(0) : (UINT64_C(1) << w) - 1; }
static inline uint64_t getf(uint64_t reg, int w, int hi) { return (reg >> (hi ? 8 : 0)) & fmask(w); }
static inline uint64_t setf(uint64_t reg, int w, int hi, uint64_t v) {      /* test set-up only */
    uint64_t m = fmask(w) << (hi ? 8 : 0); return (reg & ~m) | ((v << (hi ? 8 : 0)) & m);
}
/* register-alias rule under test: 64 replaces, 32 zero-extends, 16 and 8 keep every other bit, high byte = bits 8..15 */
static inline uint64_t wr(uint64_t reg, int w, int hi, uint64_t v) {
    switch (w) {
    case 64: return v;
    case 32: return g_fault == 25 ? ((reg & ~UINT64_C(0xffffffff)) | (v & UINT64_C(0xffffffff))) : (v & UINT64_C(0xffffffff));
    case 16: return (reg & ~UINT64_C(0xffff)) | (v & 0xffff);
    default: return hi ? ((reg & ~UINT64_C(0xff00)) | ((v & 0xff) << 8)) : ((reg & ~UINT64_C(0xff)) | (v & 0xff));
    }
}
typedef struct { uint64_t res; unsigned fl; unsigned of2; } MR;
static MR model(int op, int w, uint64_t a, uint64_t b, unsigned cin) {
    const uint64_t mask = fmask(w), msb = UINT64_C(1) << (w - 1);
    const unsigned c = (op == ADC || op == SBB) ? cin : 0;
    uint64_t r, cout;                                  /* cout: carry (or borrow) OUT of every bit position */
    unsigned of2;
    if (op == ADD || op == ADC) { r = (a + b + c) & mask; cout = (a & b) | ((a | b) & ~r); of2 = ((a ^ r) & (b ^ r) & msb) != 0; }
    else                        { r = (a - b - c) & mask; cout = (~a & b) | ((~a | b) & r); of2 = ((a ^ b) & (a ^ r) & msb) != 0; }
    unsigned cf = (cout & msb) != 0;
    unsigned af = (cout & (g_fault == 26 ? 16u : 8u)) != 0;
    unsigned into = (cout & (msb >> 1)) != 0;          /* carry into the top bit */
    unsigned of = cf ^ into;
    if (g_fault == 24) of = cf;
    unsigned pf = (__builtin_popcountll(r & 0xff) & 1) == 0;
    MR m = { r, cf * CF | pf * PF | af * AF | (r == 0) * ZF | ((r & msb) != 0) * SF | of * OF, of2 };
    return m;
}

/* ---- (C) published C spec(), transcribed from differential.c lines 12-27 ---- */
static void pub_spec(uint64_t root, uint64_t b, int w, int op, unsigned c, uint64_t *val, unsigned *fl) {
    __uint128_t M = (__uint128_t)1 << w, mask = M - 1;
    __uint128_t a = root & mask, v = b & mask, cin = (op == ADC || op == SBB) ? c : 0;
    unsigned sub = (op == SUB || op == SBB);
    __uint128_t tmp = sub ? M + a - v - cin : a + v + cin, r = tmp & mask;
    unsigned cf = sub ? (a < v + cin) : (tmp >= M);
    __int128 sa = (a & (M >> 1)) ? (__int128)a - (__int128)M : (__int128)a;
    __int128 sb = (v & (M >> 1)) ? (__int128)v - (__int128)M : (__int128)v;
    __int128 signed_result = sub ? sa - sb - cin : sa + sb + cin;
    unsigned of = signed_result < -(__int128)(M >> 1) || signed_result >= (__int128)(M >> 1);
    unsigned af = sub ? ((a & 15) < (v & 15) + cin) : ((a & 15) + (v & 15) + cin >= 16);
    unsigned p = 0; for (unsigned i = 0; i < 8; i++) p ^= (unsigned)(r >> i) & 1;
    *val = w == 32 ? (uint64_t)r : (root & ~(uint64_t)mask) | (uint64_t)r;
    *fl = cf * CF + (!p) * PF + af * AF + (r == 0) * ZF + ((r & (M >> 1)) != 0) * SF + of * OF;
}

/* ---- (T) transcriptions of the 21 published Rattle functions (bodies copied from semantics.rt / flags.rt) ---- */
typedef uint64_t (*f3)(uint64_t, uint64_t, uint64_t);
typedef uint64_t (*f2)(uint64_t, uint64_t);
typedef uint64_t (*f1)(uint64_t);
#define U uint64_t
static U tr_addcarry8(U a, U b, U c)   { return g_fault == 20 ? a + b : a + b + c; }
static U tr_subborrow8(U a, U b, U c)  { return g_fault == 1 ? 256 + b - a - c : 256 + a - b - c; }
static U tr_addcarry16(U a, U b, U c)  { return a + b + c; }
static U tr_subborrow16(U a, U b, U c) { return g_fault == 2 ? 65536 + a - b : 65536 + a - b - c; }
static U tr_addcarry32(U a, U b, U c)  { return g_fault == 4 ? (a + b + c) % 4294967296 : a + b + c; }
static U tr_subborrow32(U a, U b, U c) { return g_fault == 3 ? (4294967296 + a - b - c) % 4294967296 : 4294967296 + a - b - c; }
static U tr_write_al(U root, U v)      { return g_fault == 19 ? v : (root / 256) * 256 + v; }
static U tr_write_ax(U root, U v)      { return g_fault == 7 ? v : (root / 65536) * 65536 + v; }
static U tr_write_eax(U v)             { return g_fault == 18 ? (g_ctx_root / 4294967296) * 4294967296 + v : v; }
static U tr_write_ah(U root, U v)      { return g_fault == 5 ? (root / 65536) * 65536 + v * 256 : g_fault == 6 ? v * 256 + root % 256
                                                : (root / 65536) * 65536 + v * 256 + root % 256; }
static U tr_carry8(U a, U b, U c)      { return g_fault == 21 ? 0 : (a + b + c) / 256; }
static U tr_borrow8(U a, U b, U c)     { return g_fault == 8 ? 1 - (256 + a - b) / 256 : 1 - (256 + a - b - c) / 256; }
static U tr_auxadd8(U a, U b, U c)     { return g_fault == 13 ? (a % 16 + b % 16) / 16 : (a % 16 + b % 16 + c) / 16; }
static U tr_auxsub8(U a, U b, U c)     { return g_fault == 14 ? 1 - (16 + a % 16 - b % 16) / 16 : g_fault == 17 ? 1 - (16 + a % 16 - c) / 16
                                                : 1 - (16 + a % 16 - b % 16 - c) / 16; }
static U tr_sign8(U r)                 { return g_fault == 15 ? (r / 64) % 2 : r / 128; }
static U tr_zero8(U r)                 { return g_fault == 16 ? (r == 0 ? 0 : 1) : (r == 0 ? 1 : 0); }
static U tr_parity8(U r) {
    if (g_fault == 23) return 0;
    if (g_fault == 11) return 1 - ((r % 2 + (r / 2) % 2 + (r / 4) % 2 + (r / 8) % 2 + (r / 16) % 2 + (r / 32) % 2 + (r / 64) % 2) % 2);
    U odd = (r % 2 + (r / 2) % 2 + (r / 4) % 2 + (r / 8) % 2 + (r / 16) % 2 + (r / 32) % 2 + (r / 64) % 2 + (r / 128) % 2) % 2;
    return g_fault == 12 ? odd : 1 - odd;
}
static U tr_signed_bias8(U r)          { return (r + 128) % 256; }
static U tr_overflow_shifted(U s)      { return (s < 128 || s >= (g_fault == 22 ? 385u : 384u)) ? 1 : 0; }
static U tr_overflow_add8(U a, U b, U c) { return g_fault == 10 ? tr_overflow_shifted(tr_signed_bias8(a) + tr_signed_bias8(b))
                                                  : tr_overflow_shifted(tr_signed_bias8(a) + tr_signed_bias8(b) + c); }
static U tr_overflow_sub8(U a, U b, U c) { return g_fault == 9 ? tr_overflow_shifted(tr_signed_bias8(a) + tr_signed_bias8(b) + c)
                                                  : tr_overflow_shifted(256 + tr_signed_bias8(a) - tr_signed_bias8(b) - c); }
#undef U
typedef struct {
    f3 addcarry8, subborrow8, addcarry16, subborrow16, addcarry32, subborrow32; f2 write_al, write_ax; f1 write_eax; f2 write_ah;
    f3 carry8, borrow8, auxadd8, auxsub8; f1 sign8, zero8, parity8, signed_bias8, overflow_shifted; f3 overflow_add8, overflow_sub8;
    int has_arith, has_flags;
} Sem;
static const Sem TR = { tr_addcarry8, tr_subborrow8, tr_addcarry16, tr_subborrow16, tr_addcarry32, tr_subborrow32, tr_write_al, tr_write_ax, tr_write_eax, tr_write_ah,
    tr_carry8, tr_borrow8, tr_auxadd8, tr_auxsub8, tr_sign8, tr_zero8, tr_parity8, tr_signed_bias8, tr_overflow_shifted, tr_overflow_add8, tr_overflow_sub8, 1, 1 };
static Sem LB;   /* (L) exports of the shared libraries, filled by load_libs() */

typedef struct { uint64_t packed_cases, packed_mm, flag8_cases, flag8_mm[6], flag8_any_mm, alias_cases, alias_mm; } PubCnt;
static struct {
    uint64_t cases, arith_cases, mov_cases, by_w[4], by_w_rand[4], by_op_w[5][4], primary_by_w[4], primary_rand_by_w[4];
    uint64_t mm_dst, mm_other_reg, mm_status, mm_nonstatus, mm_any, of2_mm;
    uint64_t cspec_cases, cspec_mm, cspec_by_w[4];
    uint64_t hi_cases, a32, a32_nz, a16, a16_nz, a8lo, a8lo_nz, a8hi, a8hi_nz, a64;
    uint64_t other_reg_checks;
    PubCnt tr, lb;
} K;
static uint64_t g_base;
static int g_printed = 0;
static inline int wi(int w) { return w == 8 ? 0 : w == 16 ? 1 : w == 32 ? 2 : 3; }

static void check_pub(const Sem *S, PubCnt *C, const char *tag, const Stub *s, uint64_t pre_dst, uint64_t a, uint64_t b, unsigned cin, uint64_t hw_dst, unsigned hwfl) {
    const int w = s->w; const uint64_t hw_res = getf(hw_dst, w, s->dh);
    const unsigned c = (s->op == ADC || s->op == SBB) ? cin : 0; const int sub = (s->op == SUB || s->op == SBB);
    if (s->op != MOV && S->has_arith && w <= 32) {
        f3 f = w == 8 ? (sub ? S->subborrow8 : S->addcarry8) : w == 16 ? (sub ? S->subborrow16 : S->addcarry16) : (sub ? S->subborrow32 : S->addcarry32);
        const uint64_t p = f(a, b, c), M = UINT64_C(1) << w;
        const uint64_t cf = sub ? 1 - p / M : p / M;            /* published: bit w is carry for ADD, NO borrow for SUB */
        C->packed_cases++;
        if (p % M != hw_res || cf != ((hwfl & CF) ? 1u : 0u)) {
            C->packed_mm++;
            if (g_printed++ < 12) fprintf(stderr, "MISMATCH[%s packed] %s a=%" PRIx64 " b=%" PRIx64 " c=%u packed=%" PRIx64 " hw_res=%" PRIx64 " hwCF=%u\n", tag, s->insn, a, b, c, p, hw_res, hwfl & CF);
        }
    }
    if (s->op != MOV && S->has_flags && w == 8) {
        const uint64_t v[6] = { sub ? S->borrow8(a, b, c) : S->carry8(a, b, c), S->parity8(hw_res), sub ? S->auxsub8(a, b, c) : S->auxadd8(a, b, c),
                                S->zero8(hw_res), S->sign8(hw_res), sub ? S->overflow_sub8(a, b, c) : S->overflow_add8(a, b, c) };
        static const unsigned bit[6] = { CF, PF, AF, ZF, SF, OF }; static const char *nm[6] = { "CF", "PF", "AF", "ZF", "SF", "OF" };
        int any = 0; C->flag8_cases++;
        for (int i = 0; i < 6; i++) if (v[i] != ((hwfl & bit[i]) ? 1u : 0u)) {
            C->flag8_mm[i]++; any = 1;
            if (g_printed++ < 12) fprintf(stderr, "MISMATCH[%s flag %s] %s a=%" PRIx64 " b=%" PRIx64 " c=%u published=%" PRIu64 " hw=%u\n", tag, nm[i], s->insn, a, b, c, v[i], (hwfl & bit[i]) ? 1u : 0u);
        }
        C->flag8_any_mm += any;
    }
    if (S->has_arith && w <= 32) {                              /* published alias functions against the real destination register */
        const uint64_t v = s->op == MOV ? b : hw_res;
        g_ctx_root = pre_dst;
        const uint64_t e = w == 32 ? S->write_eax(v) : w == 16 ? S->write_ax(pre_dst, v) : s->dh ? S->write_ah(pre_dst, v) : S->write_al(pre_dst, v);
        C->alias_cases++;
        if (e != hw_dst) {
            C->alias_mm++;
            if (g_printed++ < 12) fprintf(stderr, "MISMATCH[%s alias] %s pre=%" PRIx64 " v=%" PRIx64 " published=%" PRIx64 " hw=%" PRIx64 "\n", tag, s->insn, pre_dst, v, e, hw_dst);
        }
    }
}

static void run_case(const Stub *s, uint64_t a, uint64_t b, unsigned cin, int is_rand, int primary) {
    St st;
    for (int i = 0; i < 16; i++) st.r[i] = rnd();
    st.r[s->dr] = setf(st.r[s->dr], s->w, s->dh, a);
    st.r[s->sr] = setf(st.r[s->sr], s->w, s->sh, b);
    st.fin = (g_base & ~(uint64_t)FM) | (rnd() & (FM & ~CF)) | (cin ? CF : 0);   /* the other five status flags arrive random */
    st.fout = 0;
    const St pre = st;
    a = getf(pre.r[s->dr], s->w, s->dh); b = getf(pre.r[s->sr], s->w, s->sh);    /* re-read: operands may overlap */
    run_stub(&st, s->fn);
    const int w = s->w, k = wi(w);
    const unsigned hwfl = (unsigned)(st.fout & LOW12);
    uint64_t exdst; unsigned exfl;
    if (s->op == MOV) { exdst = wr(pre.r[s->dr], w, s->dh, b); exfl = (unsigned)(pre.fin & LOW12); }
    else {
        MR m = model(s->op, w, a, b, cin); exdst = wr(pre.r[s->dr], w, s->dh, m.res); exfl = (unsigned)((pre.fin & LOW12 & ~(uint64_t)FM) | m.fl);
        if (m.of2 != ((m.fl & OF) != 0) && g_fault != 24) K.of2_mm++;
    }
    int bad = 0;
    if (st.r[s->dr] != exdst) { K.mm_dst++; bad = 1; }
    for (int i = 0; i < 16; i++) if (i != RSP && i != s->dr) { K.other_reg_checks++; if (st.r[i] != pre.r[i]) { K.mm_other_reg++; bad = 1; } }
    if ((hwfl & FM) != (exfl & FM)) { K.mm_status++; bad = 1; }
    if ((hwfl & ~(unsigned)FM) != (exfl & ~(unsigned)FM)) { K.mm_nonstatus++; bad = 1; }
    if (bad) {
        K.mm_any++;
        if (g_printed++ < 12) fprintf(stderr, "MISMATCH[model] %s a=%" PRIx64 " b=%" PRIx64 " cin=%u pre_dst=%" PRIx64 " hw_dst=%" PRIx64 " model_dst=%" PRIx64 " hw_fl=%03x model_fl=%03x fin=%03x\n",
            s->insn, a, b, cin, pre.r[s->dr], st.r[s->dr], exdst, hwfl, exfl, (unsigned)(pre.fin & LOW12));
    }
    K.cases++; K.by_w[k]++; K.by_op_w[s->op][k]++;
    if (s->op == MOV) K.mov_cases++; else { K.arith_cases++; if (is_rand) K.by_w_rand[k]++; if (primary) { K.primary_by_w[k]++; if (is_rand) K.primary_rand_by_w[k]++; } }
    if (s->dh || s->sh) K.hi_cases++;
    if (w == 64) K.a64++;
    else if (w == 32) { K.a32++; if (pre.r[s->dr] >> 32) K.a32_nz++; }
    else if (w == 16) { K.a16++; if (pre.r[s->dr] >> 16) K.a16_nz++; }
    else if (s->dh) { K.a8hi++; if (pre.r[s->dr] & ~UINT64_C(0xff00)) K.a8hi_nz++; }
    else { K.a8lo++; if (pre.r[s->dr] >> 8) K.a8lo_nz++; }
    if (s->op != MOV && !s->dh) {                               /* published C spec() has no high-byte destination */
        uint64_t val; unsigned fl; pub_spec(pre.r[s->dr], b, w, s->op, cin, &val, &fl);
        K.cspec_cases++; K.cspec_by_w[k]++;
        if (val != st.r[s->dr] || fl != (hwfl & FM)) {
            K.cspec_mm++;
            if (g_printed++ < 12) fprintf(stderr, "MISMATCH[C spec] %s a=%" PRIx64 " b=%" PRIx64 " cin=%u spec=%" PRIx64 "/%03x hw=%" PRIx64 "/%03x\n", s->insn, a, b, cin, val, fl, st.r[s->dr], hwfl & FM);
        }
    }
    check_pub(&TR, &K.tr, "transcription", s, pre.r[s->dr], a, b, cin, st.r[s->dr], hwfl);
    if (LB.has_arith || LB.has_flags) check_pub(&LB, &K.lb, "library", s, pre.r[s->dr], a, b, cin, st.r[s->dr], hwfl);
}

static int edges(int w, uint64_t *e) {
    const uint64_t m = fmask(w), top = UINT64_C(1) << (w - 1);
    const uint64_t c[] = { 0, 1, 2, 3, 7, 8, 9, 0xe, 0xf, 0x10, 0x11, 0x1f, 0x20, 0x7e, 0x7f, 0x80, 0x81, 0xef, 0xf0, 0xf1, 0xfe, 0xff, 0x100, 0x101, 0x10f, 0x110,
        0xfff, 0x1000, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff, 0x10000, 0x10001, 0x7fffffff, 0x80000000, 0x80000001, 0xfffffffe, 0xffffffff,
        UINT64_C(0x100000000), UINT64_C(0x100000001), top - 2, top - 1, top, top + 1, top + 0xf, top + 0x10, (top - 1) & ~UINT64_C(0xf), (top - 1) & ~UINT64_C(0x1f),
        top | 0xf, top | 0x10, m - 0x11, m - 0x10, m - 0xf, m - 2, m - 1, m,
        UINT64_C(0x5555555555555555), UINT64_C(0xaaaaaaaaaaaaaaaa), UINT64_C(0x0f0f0f0f0f0f0f0f), UINT64_C(0xf0f0f0f0f0f0f0f0),
        UINT64_C(0x00ff00ff00ff00ff), UINT64_C(0xff00ff00ff00ff00), UINT64_C(0x0123456789abcdef), UINT64_C(0xfedcba9876543210) };
    int n = 0;
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) { uint64_t v = c[i] & m; int dup = 0; for (int j = 0; j < n; j++) if (e[j] == v) dup = 1; if (!dup) e[n++] = v; }
    return n;
}

static void plan_arith(const Stub *s, int primary, uint64_t nrand, uint64_t nbias, uint64_t nstruct) {
    const int w = s->w; const uint64_t m = fmask(w), top = UINT64_C(1) << (w - 1);
    if (w == 8) {
        for (unsigned a = 0; a < 256; a++) for (unsigned b = 0; b < 256; b++) for (unsigned c = 0; c < 2; c++) run_case(s, a, b, c, 0, primary);
    } else {
        uint64_t e[96]; const int n = edges(w, e);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (unsigned c = 0; c < 2; c++) run_case(s, e[i], e[j], c, 0, primary);
        for (uint64_t k = 0; k < nstruct; k++) {                /* related operands: zero results, all-ones, long carry chains */
            const uint64_t a = rnd() & m;
            const uint64_t bs[] = { a, ~a, 0 - a, ~a - 1, 1 - a, a + 1, a - 1, a ^ top, a >> 1, a << 1, top - a, (m >> 1) - a, ~a + 2, a ^ 1, a ^ 0x10, a ^ 0xf };
            for (size_t j = 0; j < sizeof bs / sizeof *bs; j++) for (unsigned c = 0; c < 2; c++) run_case(s, a, bs[j] & m, c, 0, primary);
        }
    }
    for (uint64_t k = 0; k < nrand; k++) { const uint64_t a = rnd() & m, b = rnd() & m; for (unsigned c = 0; c < 2; c++) run_case(s, a, b, c, 1, primary); }
    for (uint64_t k = 0; k < nbias; k++) {                      /* sparse / dense bit patterns */
        uint64_t a = (rnd() & rnd()) & m, b = (rnd() | rnd()) & m; if (k & 1) { uint64_t t = a; a = b; b = t; }
        for (unsigned c = 0; c < 2; c++) run_case(s, a, b, c, 0, primary);
    }
}
static void plan_mov(const Stub *s, uint64_t nrand) {
    const int w = s->w; const uint64_t m = fmask(w);
    if (w == 8) { for (int rep = 0; rep < 64; rep++) for (unsigned b = 0; b < 256; b++) run_case(s, rnd() & m, b, (unsigned)(rnd() & 1), 0, 0); }
    else { uint64_t e[96]; const int n = edges(w, e); for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) run_case(s, e[i], e[j], (unsigned)((i ^ j) & 1), 0, 0); }
    for (uint64_t k = 0; k < nrand; k++) run_case(s, rnd() & m, rnd() & m, (unsigned)(rnd() & 1), 1, 0);
}

/* ---- (L) shared-library exports ---- */
static void *sym(void *h, const char *pfx, const char *n) {
    char buf[96]; snprintf(buf, sizeof buf, "%s%s", pfx, n); void *p = dlsym(h, buf);
    if (!p) { fprintf(stderr, "missing export %s\n", buf); exit(3); } return p;
}
static void load_libs(const char *arith, const char *flags, const char *pfx) {
    if (arith) { void *h = dlopen(arith, RTLD_NOW | RTLD_LOCAL); if (!h) { fprintf(stderr, "dlopen %s: %s\n", arith, dlerror()); exit(3); }
        LB.addcarry8 = (f3)sym(h, pfx, "addcarry8"); LB.subborrow8 = (f3)sym(h, pfx, "subborrow8"); LB.addcarry16 = (f3)sym(h, pfx, "addcarry16");
        LB.subborrow16 = (f3)sym(h, pfx, "subborrow16"); LB.addcarry32 = (f3)sym(h, pfx, "addcarry32"); LB.subborrow32 = (f3)sym(h, pfx, "subborrow32");
        LB.write_al = (f2)sym(h, pfx, "write_al"); LB.write_ax = (f2)sym(h, pfx, "write_ax"); LB.write_eax = (f1)sym(h, pfx, "write_eax"); LB.write_ah = (f2)sym(h, pfx, "write_ah");
        LB.has_arith = 1; }
    if (flags) { void *h = dlopen(flags, RTLD_NOW | RTLD_LOCAL); if (!h) { fprintf(stderr, "dlopen %s: %s\n", flags, dlerror()); exit(3); }
        LB.carry8 = (f3)sym(h, pfx, "carry8"); LB.borrow8 = (f3)sym(h, pfx, "borrow8"); LB.auxadd8 = (f3)sym(h, pfx, "auxadd8"); LB.auxsub8 = (f3)sym(h, pfx, "auxsub8");
        LB.sign8 = (f1)sym(h, pfx, "sign8"); LB.zero8 = (f1)sym(h, pfx, "zero8"); LB.parity8 = (f1)sym(h, pfx, "parity8"); LB.signed_bias8 = (f1)sym(h, pfx, "signed_bias8");
        LB.overflow_shifted = (f1)sym(h, pfx, "overflow_shifted"); LB.overflow_add8 = (f3)sym(h, pfx, "overflow_add8"); LB.overflow_sub8 = (f3)sym(h, pfx, "overflow_sub8");
        LB.has_flags = 1; }
}
/* library exports against the C transcriptions, on the functions' own domains */
static void lib_parity(uint64_t *cases, uint64_t *mm) {
    uint64_t n = 0, bad = 0;
    #define CMP(x, y) do { n++; if ((x) != (y)) { bad++; if (g_printed++ < 12) fprintf(stderr, "MISMATCH[library vs transcription] %s\n", #x); } } while (0)
    if (LB.has_arith) {
        for (uint64_t a = 0; a < 256; a++) for (uint64_t b = 0; b < 256; b++) for (uint64_t c = 0; c < 2; c++) { CMP(LB.addcarry8(a, b, c), tr_addcarry8(a, b, c)); CMP(LB.subborrow8(a, b, c), tr_subborrow8(a, b, c)); }
        for (int w = 16; w <= 32; w *= 2) {
            uint64_t e[96]; const int ne = edges(w, e); const uint64_t m = fmask(w);
            f3 la = w == 16 ? LB.addcarry16 : LB.addcarry32, ls = w == 16 ? LB.subborrow16 : LB.subborrow32, ta = w == 16 ? tr_addcarry16 : tr_addcarry32, ts = w == 16 ? tr_subborrow16 : tr_subborrow32;
            for (int i = 0; i < ne; i++) for (int j = 0; j < ne; j++) for (uint64_t c = 0; c < 2; c++) { CMP(la(e[i], e[j], c), ta(e[i], e[j], c)); CMP(ls(e[i], e[j], c), ts(e[i], e[j], c)); }
            for (int k = 0; k < 200000; k++) { const uint64_t a = rnd() & m, b = rnd() & m, c = rnd() & 1; CMP(la(a, b, c), ta(a, b, c)); CMP(ls(a, b, c), ts(a, b, c)); }
        }
        uint64_t e64[96]; const int n64 = edges(64, e64);
        for (int i = 0; i < n64 + 2000; i++) { const uint64_t root = i < n64 ? e64[i] : rnd();
            for (uint64_t v = 0; v < 256; v++) { CMP(LB.write_al(root, v), tr_write_al(root, v)); CMP(LB.write_ah(root, v), tr_write_ah(root, v)); }
            uint64_t e16[96]; const int n16 = edges(16, e16); for (int j = 0; j < n16; j++) CMP(LB.write_ax(root, e16[j]), tr_write_ax(root, e16[j]));
            for (int j = 0; j < 64; j++) { const uint64_t v = rnd() & 0xffff; CMP(LB.write_ax(root, v), tr_write_ax(root, v)); } }
        uint64_t e32[96]; const int n32 = edges(32, e32); for (int j = 0; j < n32; j++) CMP(LB.write_eax(e32[j]), tr_write_eax(e32[j]));
        for (int k = 0; k < 200000; k++) { const uint64_t v = rnd() & UINT64_C(0xffffffff); CMP(LB.write_eax(v), tr_write_eax(v)); }
    }
    if (LB.has_flags) {
        for (uint64_t a = 0; a < 256; a++) for (uint64_t b = 0; b < 256; b++) for (uint64_t c = 0; c < 2; c++) {
            CMP(LB.carry8(a, b, c), tr_carry8(a, b, c)); CMP(LB.borrow8(a, b, c), tr_borrow8(a, b, c)); CMP(LB.auxadd8(a, b, c), tr_auxadd8(a, b, c));
            CMP(LB.auxsub8(a, b, c), tr_auxsub8(a, b, c)); CMP(LB.overflow_add8(a, b, c), tr_overflow_add8(a, b, c)); CMP(LB.overflow_sub8(a, b, c), tr_overflow_sub8(a, b, c)); }
        for (uint64_t r = 0; r < 256; r++) { CMP(LB.sign8(r), tr_sign8(r)); CMP(LB.zero8(r), tr_zero8(r)); CMP(LB.parity8(r), tr_parity8(r)); CMP(LB.signed_bias8(r), tr_signed_bias8(r)); }
        for (uint64_t s = 0; s < 512; s++) CMP(LB.overflow_shifted(s), tr_overflow_shifted(s));
    }
    #undef CMP
    *cases = n; *mm = bad;
}

static void run_all(uint64_t nrand_primary, uint64_t nrand_other, uint64_t nbias, uint64_t nstruct, uint64_t nmov, int reduced) {
    for (int i = 0; i < NSTUB; i++) {
        const Stub *s = &stubs[i];
        const int primary = strstr(s->name, "_a_c_") != NULL;
        if (reduced && !(primary || strstr(s->name, "ah_cl") != NULL)) continue;
        if (s->op == MOV) plan_mov(s, nmov);
        else plan_arith(s, primary, primary ? nrand_primary : nrand_other, nbias, nstruct);
    }
}
static uint64_t pub_total(const PubCnt *c) { return c->packed_mm + c->flag8_any_mm + c->alias_mm; }
static const char *fault_name[] = { "", "T subborrow8 swapped operands", "T subborrow16 ignores borrow-in", "T subborrow32 drops the no-borrow bit", "T addcarry32 drops the carry bit",
    "T write_ah clobbers AL", "T write_ah clears bits 16..63", "T write_ax zero-extends", "T borrow8 ignores borrow-in", "T overflow_sub8 uses the ADD rule", "T overflow_add8 ignores carry-in",
    "T parity8 ignores bit 7", "T parity8 odd instead of even", "T auxadd8 ignores carry-in", "T auxsub8 ignores borrow-in", "T sign8 from bit 6", "T zero8 inverted",
    "T auxsub8 ignores the subtrahend nibble (the 'consistent non-x86' variant)", "T write_eax keeps the upper half (authors' bad_eax)", "T write_al zero-extends (authors' bad_al)",
    "T addcarry8 loses carry-in (authors' bad_adc)", "T carry8 always 0 (authors' bad_carry)", "T overflow_shifted threshold 385 (authors' bad_overflow)", "T parity8 always 0 (authors' bad_parity)",
    "M my model: OF := CF", "M my model: 32-bit write keeps the upper half", "M my model: AF from bit 4" };
enum { NFAULT = sizeof fault_name / sizeof *fault_name - 1 };

int main(int argc, char **argv) {
    const char *la = NULL, *lf = NULL, *pfx = ""; uint64_t sd = UINT64_C(0x20261226c1a0de), nrand = 250000; int selftest = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--lib-arith") && i + 1 < argc) la = argv[++i];
        else if (!strcmp(argv[i], "--lib-flags") && i + 1 < argc) lf = argv[++i];
        else if (!strcmp(argv[i], "--prefix") && i + 1 < argc) pfx = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) sd = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--nrand") && i + 1 < argc) nrand = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--selftest")) selftest = 1;
        else { fprintf(stderr, "bad argument %s\n", argv[i]); return 2; }
    }
    { uint64_t f; __asm__ volatile("pushfq\n\tpopq %0" : "=r"(f)); g_base = f & LOW12 & ~(uint64_t)0x500; }   /* TF and DF kept clear */
    seed(sd); load_libs(la, lf, pfx);
    if (selftest) {
        int undetected = 0;
        for (int f = 1; f <= NFAULT; f++) {
            memset(&K, 0, sizeof K); g_fault = f; g_printed = 1000; seed(sd);
            run_all(2000, 0, 200, 50, 2000, 1);
            const uint64_t det = fault_name[f][0] == 'M' ? K.mm_any : pub_total(&K.tr);
            printf("selftest fault %2d cases=%" PRIu64 " detected_mismatches=%" PRIu64 " %s :: %s\n", f, K.cases, det, det ? "DETECTED" : "NOT-DETECTED", fault_name[f]);
            if (!det) undetected++;
        }
        printf("selftest faults=%d undetected=%d\n", NFAULT, undetected);
        return undetected ? 1 : 0;
    }
    run_all(nrand, 50000, 20000, 2000, 50000, 0);
    uint64_t lpc = 0, lpm = 0; lib_parity(&lpc, &lpm);
    printf("seed=0x%" PRIx64 " stubs=%d nrand_pairs_primary=%" PRIu64 " libs=%s%s\n", sd, NSTUB, nrand, LB.has_arith ? "arith " : "", LB.has_flags ? "flags" : "");
    printf("instructions_executed=%" PRIu64 " arithmetic=%" PRIu64 " mov=%" PRIu64 " with_high_byte_operand=%" PRIu64 "\n", K.cases, K.arith_cases, K.mov_cases, K.hi_cases);
    for (int k = 0; k < 4; k++) printf("width=%d all=%" PRIu64 " ADD=%" PRIu64 " ADC=%" PRIu64 " SUB=%" PRIu64 " SBB=%" PRIu64 " MOV=%" PRIu64 " uniform_random_arith=%" PRIu64 " primary_rax_rcx_arith=%" PRIu64 " primary_uniform_random=%" PRIu64 "\n",
        8 << k, K.by_w[k], K.by_op_w[ADD][k], K.by_op_w[ADC][k], K.by_op_w[SUB][k], K.by_op_w[SBB][k], K.by_op_w[MOV][k], K.by_w_rand[k], K.primary_by_w[k], K.primary_rand_by_w[k]);
    printf("M my_model: mismatch_cases=%" PRIu64 " (dst_register=%" PRIu64 " other_register=%" PRIu64 " six_status_flags=%" PRIu64 " other_flag_bits=%" PRIu64 ") other_register_comparisons=%" PRIu64 " of_two_formulas_disagree=%" PRIu64 "\n",
        K.mm_any, K.mm_dst, K.mm_other_reg, K.mm_status, K.mm_nonstatus, K.other_reg_checks, K.of2_mm);
    printf("alias: dst64=%" PRIu64 " dst32=%" PRIu64 " (upper half nonzero before: %" PRIu64 ") dst16=%" PRIu64 " (bits above nonzero: %" PRIu64 ") dst8low=%" PRIu64 " (bits above nonzero: %" PRIu64 ") dst8high=%" PRIu64 " (other bits nonzero: %" PRIu64 ")\n",
        K.a64, K.a32, K.a32_nz, K.a16, K.a16_nz, K.a8lo, K.a8lo_nz, K.a8hi, K.a8hi_nz);
    printf("C published_C_spec: cases=%" PRIu64 " (w8=%" PRIu64 " w16=%" PRIu64 " w32=%" PRIu64 " w64=%" PRIu64 ") mismatches=%" PRIu64 "\n", K.cspec_cases, K.cspec_by_w[0], K.cspec_by_w[1], K.cspec_by_w[2], K.cspec_by_w[3], K.cspec_mm);
    const PubCnt *pc[2] = { &K.tr, &K.lb }; const char *pn[2] = { "T rattle_transcription", "L rattle_library_exports" };
    for (int i = 0; i < 2; i++) printf("%s: packed_result_and_carry cases=%" PRIu64 " mismatches=%" PRIu64 " | flags8 cases=%" PRIu64 " mismatches CF=%" PRIu64 " PF=%" PRIu64 " AF=%" PRIu64 " ZF=%" PRIu64 " SF=%" PRIu64 " OF=%" PRIu64 " | alias cases=%" PRIu64 " mismatches=%" PRIu64 "\n",
        pn[i], pc[i]->packed_cases, pc[i]->packed_mm, pc[i]->flag8_cases, pc[i]->flag8_mm[0], pc[i]->flag8_mm[1], pc[i]->flag8_mm[2], pc[i]->flag8_mm[3], pc[i]->flag8_mm[4], pc[i]->flag8_mm[5], pc[i]->alias_cases, pc[i]->alias_mm);
    printf("library_vs_transcription: comparisons=%" PRIu64 " mismatches=%" PRIu64 "\n", lpc, lpm);
    const uint64_t total = K.mm_any + K.of2_mm + K.cspec_mm + pub_total(&K.tr) + pub_total(&K.lb) + lpm;
    printf("TOTAL_MISMATCHES=%" PRIu64 "\n", total);
    return total ? 1 : 0;
}
