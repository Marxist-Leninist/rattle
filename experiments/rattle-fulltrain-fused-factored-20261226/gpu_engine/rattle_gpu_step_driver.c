/*
 * Zero-Python Native C / CUDA-Driver Whole-Step GPU Training Engine
 *
 * Loads either:
 *   - Rattle-emitted sm_75 PTX (`rattle_fused_factored_sm75.cubin`), OR
 *   - Matched nvcc -O3 CUDA C++ (`cuda_fulltrain_kernels.cubin`), OR
 *   - NVIDIA cuBLAS SGEMM (`use_cublas=1`)
 * alongside verified `rattle_fullgraph_nn_sm75.cubin` (LayerNorm, RoPE, GELU, SDPA, CE, Emb).
 *
 * Executes the ENTIRE forward + cross-entropy + backward + fused optimizer step in ONE C call:
 *   - ZERO Python per-op dispatch overhead
 *   - ZERO per-step GPU memory allocations (100% pre-allocated flat workspace!)
 *   - ZERO PyTorch compute ops / autograd
 *   - Supports BOTH Standard 4L Transformer (n_unique=4, k_loops=1) AND K=2 Looped (n_unique=2, k_loops=2)
 *   - Supports opt_mode:
 *       0 = Unfused Full AdamW (writes dW, full (m,v) state)
 *       1 = Fused-Exact Factored AdamW (dW + inline row/col sq -> rc_ema -> factored 2D update; zero v matrix!)
 *       2 = TRUE ZERO-dW FUSED EPILOGUE (dW stays in registers, updates W & m in-place, zero dW & zero v DRAM!)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

typedef int CUresult;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
    unsigned, CUstream, void**, void**
);
typedef CUresult (*fn_cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);
typedef CUresult (*fn_cuCtxSynchronize)(void);

// Optional cuBLAS dynamic interface (only loaded when use_cublas == 1)
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef cublasStatus_t (*fn_cublasCreate)(cublasHandle_t*);
typedef cublasStatus_t (*fn_cublasSgemm)(
    cublasHandle_t, int transa, int transb,
    int m, int n, int k,
    const float* alpha, const float* A, int lda,
    const float* B, int ldb,
    const float* beta, float* C, int ldc
);
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1

#define MAX_BLOCKS 8
#define MAX_LAYERS 8

typedef struct {
    // 2D matrix param (J x I)
    uint64_t W;
    uint64_t dW;       // 0 in Zero-dW mode!
    uint64_t M;
    uint64_t V;        // only used in opt_mode==0 (unfused full AdamW)
    uint64_t r_ema;    // J floats (factored)
    uint64_t c_ema;    // I floats (factored)
    uint64_t r_sq;     // J floats
    uint64_t c_sq;     // I floats
    uint64_t inv_mr;   // 1 float
    uint32_t J, I;
} Mat2D;

typedef struct {
    // 1D or Embedding param (N floats)
    uint64_t W, dW, M, V;
    uint32_t N;
    float wd_mult;
} Param1D;

typedef struct {
    Param1D n1_g, n1_b, n2_g, n2_b;
    Mat2D w_qkv, w_out, w_up, w_down;
} BlockParams;

typedef struct {
    // Per-effective-layer saved activations (pre-allocated once!)
    uint64_t x_in;   // (B, T, D)
    uint64_t x_n1;   // (B, T, D)
    uint64_t m1;     // (R,)
    uint64_t rs1;    // (R,)
    uint64_t Q;      // (B, H, T, hd)
    uint64_t K;      // (B, H, T, hd)
    uint64_t V;      // (B, H, T, hd)
    uint64_t P;      // (B, H, T, T)
    uint64_t O;      // (B, H, T, hd)
    uint64_t O_flat; // (B, T, D)
    uint64_t x1;     // (B, T, D)
    uint64_t x_n2;   // (B, T, D)
    uint64_t m2;     // (R,)
    uint64_t rs2;    // (R,)
    uint64_t h_up;   // (B, T, FF)
    uint64_t h_act;  // (B, T, FF)
} LayerCache;

typedef struct {
    uint32_t n_unique, k_loops, B, T, D, FF, H, hd, V;
    uint32_t opt_mode;   // 0=unfused AdamW, 1=fused-exact factored, 2=fused-zeroDW factored
    uint32_t use_cublas; // 0=PTX/CUDA 32x32, 1=cuBLAS SGEMM
    uint32_t _pad0;

    Param1D emb;
    Param1D lnf_g, lnf_b;
    Mat2D lm_head;
    BlockParams blocks[MAX_BLOCKS];
    LayerCache caches[MAX_LAYERS];

    // Pre-allocated shared scratch buffers (ZERO per-step allocation!)
    uint64_t cos_t, sin_t;     // (T, hd/2)
    uint64_t x_final;          // (B, T, D)
    uint64_t x_lnf;            // (B, T, D)
    uint64_t mf, rsf;          // (R,)
    uint64_t logits;           // (R, V)
    uint64_t dlogits;          // (R, V)
    uint64_t buf_qkv;          // (B, T, 3*D)
    uint64_t buf_Q0, buf_K0;   // (B, H, T, hd)
    uint64_t buf_attn_out;     // (B, T, D)
    uint64_t buf_mlp_out;      // (B, T, D)
    uint64_t buf_dy_a, buf_dy_b; // (B, T, D) ping-pong grad buffers
    uint64_t buf_dh_act, buf_dh_up; // (B, T, FF)
    uint64_t buf_dx_n;         // (B, T, D)
    uint64_t buf_dO_flat;      // (B, T, D)
    uint64_t buf_dO, buf_dQ, buf_dK, buf_dV, buf_dQ0, buf_dK0; // (B, H, T, hd)
    uint64_t buf_dS;           // (B, H, T, T)
    uint64_t buf_dqkv;         // (B, T, 3*D)
} StepCtx;

typedef struct {
    void* libcuda;
    fn_cuModuleLoadData cuModuleLoadData;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuLaunchKernel cuLaunchKernel;
    fn_cuMemsetD32Async cuMemsetD32Async;
    fn_cuCtxSynchronize cuCtxSynchronize;

    void* libcublas;
    fn_cublasCreate cublasCreate;
    fn_cublasSgemm cublasSgemm;
    cublasHandle_t blas_handle;

    CUmodule mod_fg;
    CUmodule mod_opt;

    // From rattle_fullgraph_nn_sm75.cubin (RoPE, GELU, CE, Emb, QKV/Head layouts, add_inplace)
    CUfunction rope_fwd, rope_bwd;
    CUfunction gelu_fwd, gelu_bwd;
    CUfunction ce_fwd_bwd, emb_fwd, emb_bwd;
    CUfunction add_inplace, split_qkv, merge_qkv_bwd, bhtd_bthd;

    // From gemm+opt+flash cubin (either Rattle sm_75 PTX OR matched nvcc -O3 CUDA C++!)
    CUfunction gemm32_fwd, gemm32_dx, gemm32_dw_sq, gemm32_dw_zerodw;
    CUfunction rc_ema_upd, factored_2d, adamw_1d_zero, add_out;
    CUfunction flash_sdpa_fwd, flash_sdpa_bwd_dq, flash_sdpa_bwd_dkv;
    CUfunction ln_warp_fwd, ln_warp_bwd_dx, ln_tiled_bwd_dgdb;

    uint64_t launch_count;
} Engine;

static void chk(CUresult rc, const char* msg) {
    if (rc != 0) {
        fprintf(stderr, "CUDA Driver error %d in %s\n", rc, msg);
        exit(1);
    }
}

static uint8_t* read_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "Short read %s\n", path); exit(1); }
    buf[sz] = 0;
    fclose(f);
    return buf;
}

static CUfunction get_fn(Engine* e, CUmodule m, const char* name) {
    CUfunction fn = NULL;
    chk(e->cuModuleGetFunction(&fn, m, name), name);
    return fn;
}

void* engine_create(const char* fg_cubin, const char* opt_cubin, int enable_cublas) {
    Engine* e = (Engine*)calloc(1, sizeof(Engine));
    e->libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!e->libcuda) { fprintf(stderr, "dlopen libcuda failed\n"); exit(1); }
    e->cuModuleLoadData = (fn_cuModuleLoadData)dlsym(e->libcuda, "cuModuleLoadData");
    e->cuModuleGetFunction = (fn_cuModuleGetFunction)dlsym(e->libcuda, "cuModuleGetFunction");
    e->cuLaunchKernel = (fn_cuLaunchKernel)dlsym(e->libcuda, "cuLaunchKernel");
    e->cuMemsetD32Async = (fn_cuMemsetD32Async)dlsym(e->libcuda, "cuMemsetD32Async");
    e->cuCtxSynchronize = (fn_cuCtxSynchronize)dlsym(e->libcuda, "cuCtxSynchronize");

    uint8_t* b1 = read_file(fg_cubin);
    chk(e->cuModuleLoadData(&e->mod_fg, b1), "load fg cubin");
    free(b1);
    uint8_t* b2 = read_file(opt_cubin);
    chk(e->cuModuleLoadData(&e->mod_opt, b2), "load opt cubin");
    free(b2);

    e->rope_fwd = get_fn(e, e->mod_fg, "rgpu_rope_fwd");
    e->rope_bwd = get_fn(e, e->mod_fg, "rgpu_rope_bwd");
    e->gelu_fwd = get_fn(e, e->mod_fg, "rgpu_gelu_fwd");
    e->gelu_bwd = get_fn(e, e->mod_fg, "rgpu_gelu_bwd");
    e->ce_fwd_bwd = get_fn(e, e->mod_fg, "rgpu_ce_fwd_bwd");
    e->emb_fwd = get_fn(e, e->mod_fg, "rgpu_emb_fwd");
    e->emb_bwd = get_fn(e, e->mod_fg, "rgpu_emb_bwd");
    e->add_inplace = get_fn(e, e->mod_fg, "rgpu_add_inplace");
    e->split_qkv = get_fn(e, e->mod_fg, "rgpu_split_qkv");
    e->merge_qkv_bwd = get_fn(e, e->mod_fg, "rgpu_merge_qkv_bwd");
    e->bhtd_bthd = get_fn(e, e->mod_fg, "rgpu_bhtd_bthd");

    e->gemm32_fwd = get_fn(e, e->mod_opt, "rgpu_gemm64_fwd");
    e->gemm32_dx = get_fn(e, e->mod_opt, "rgpu_gemm64_dx");
    e->gemm32_dw_sq = get_fn(e, e->mod_opt, "rgpu_gemm64_dw_factored_sq");
    e->gemm32_dw_zerodw = get_fn(e, e->mod_opt, "rgpu_gemm64_dw_zerodw_opt");
    e->rc_ema_upd = get_fn(e, e->mod_opt, "rgpu_factored_rc_ema_update");
    e->factored_2d = get_fn(e, e->mod_opt, "rgpu_factored_adamw_2d");
    e->adamw_1d_zero = get_fn(e, e->mod_opt, "rgpu_adamw_1d_zero");
    e->add_out = get_fn(e, e->mod_opt, "rgpu_add_out");
    e->flash_sdpa_fwd = get_fn(e, e->mod_opt, "rgpu_flash_sdpa_fwd");
    e->flash_sdpa_bwd_dq = get_fn(e, e->mod_opt, "rgpu_flash_sdpa_bwd_dq");
    e->flash_sdpa_bwd_dkv = get_fn(e, e->mod_opt, "rgpu_flash_sdpa_bwd_dkv");
    e->ln_warp_fwd = get_fn(e, e->mod_opt, "rgpu_ln_warp_fwd");
    e->ln_warp_bwd_dx = get_fn(e, e->mod_opt, "rgpu_ln_warp_bwd_dx");
    e->ln_tiled_bwd_dgdb = get_fn(e, e->mod_opt, "rgpu_ln_tiled_bwd_dgdb");

    if (enable_cublas) {
        e->libcublas = dlopen("libcublas.so.13", RTLD_LAZY);
        if (!e->libcublas) e->libcublas = dlopen("libcublas.so.12", RTLD_LAZY);
        if (!e->libcublas) e->libcublas = dlopen("libcublas.so", RTLD_LAZY);
        if (!e->libcublas) { fprintf(stderr, "dlopen libcublas failed\n"); exit(1); }
        e->cublasCreate = (fn_cublasCreate)dlsym(e->libcublas, "cublasCreate_v2");
        e->cublasSgemm = (fn_cublasSgemm)dlsym(e->libcublas, "cublasSgemm_v2");
        if (e->cublasCreate(&e->blas_handle) != 0) { fprintf(stderr, "cublasCreate failed\n"); exit(1); }
    }
    return (void*)e;
}

uint64_t engine_get_launches(void* ptr) { return ((Engine*)ptr)->launch_count; }
void engine_reset_launches(void* ptr) { ((Engine*)ptr)->launch_count = 0; }
size_t engine_ctx_sizeof(void) { return sizeof(StepCtx); }
void engine_sync(void* ptr) { ((Engine*)ptr)->cuCtxSynchronize(); }

static inline void launch(Engine* e, CUfunction fn, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args) {
    CUresult rc = e->cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, NULL, args, NULL);
    if (rc != 0) { fprintf(stderr, "cuLaunchKernel rc=%d\n", rc); exit(1); }
    e->launch_count++;
}

// Row-major helpers using either PTX/CUDA 64x64 or cuBLAS (column-major transpose identity!)
static void do_gemm_fwd(Engine* e, int use_blas, uint64_t A, uint64_t W, uint64_t Y, uint32_t R, uint32_t I, uint32_t J) {
    if (use_blas) {
        float alpha = 1.f, beta = 0.f;
        e->cublasSgemm(e->blas_handle, CUBLAS_OP_T, CUBLAS_OP_N, (int)J, (int)R, (int)I,
                       &alpha, (const float*)W, (int)I, (const float*)A, (int)I, &beta, (float*)Y, (int)J);
        e->launch_count++;
    } else {
        void* args[] = { &A, &W, &Y, &R, &I, &J };
        launch(e, e->gemm32_fwd, (J + 63) / 64, (R + 63) / 64, 16, 16, args);
    }
}

static void do_gemm_dx(Engine* e, int use_blas, uint64_t dY, uint64_t W, uint64_t dA, uint32_t R, uint32_t J, uint32_t I) {
    if (use_blas) {
        float alpha = 1.f, beta = 0.f;
        e->cublasSgemm(e->blas_handle, CUBLAS_OP_N, CUBLAS_OP_N, (int)I, (int)R, (int)J,
                       &alpha, (const float*)W, (int)I, (const float*)dY, (int)J, &beta, (float*)dA, (int)I);
        e->launch_count++;
    } else {
        void* args[] = { &dY, &W, &dA, &R, &J, &I };
        launch(e, e->gemm32_dx, (I + 63) / 64, (R + 63) / 64, 16, 16, args);
    }
}

static void do_gemm_dw_and_maybe_opt(
    Engine* e, const StepCtx* c, const Mat2D* mat, uint64_t dY, uint64_t A, uint32_t R,
    uint32_t dw_mode, // 0=write+reduce, 1=accum(no-red), 2=accum+reduce, 3=write-only
    uint32_t step_t,
    float lr, float beta1, float inv_bc1, float beta2, float inv_bc2, float eps, float wd, float clip
) {
    uint32_t J = mat->J, I = mat->I;
    if (c->opt_mode == 2 && c->k_loops == 1 && dw_mode == 0 && !c->use_cublas) {
        // TRUE ZERO-dW FUSED BACKWARD-dW + FACTORED ADAMW EPILOGUE!
        uint64_t W = mat->W, M = mat->M, re = mat->r_ema, ce = mat->c_ema, imr = mat->inv_mr, rs = mat->r_sq, cs = mat->c_sq;
        void* args[] = { &dY, &A, &W, &M, &re, &ce, &imr, &rs, &cs, &R, &J, &I, &lr, &beta1, &inv_bc1, &eps, &wd, &clip };
        launch(e, e->gemm32_dw_zerodw, (I + 63) / 64, (J + 63) / 64, 16, 16, args);
        if (step_t == 1) {
            e->cuMemsetD32Async((CUdeviceptr)re, 0, (size_t)J, NULL);
            e->cuMemsetD32Async((CUdeviceptr)ce, 0, (size_t)I, NULL);
        }
        void* rargs[] = { &re, &ce, &rs, &cs, &imr, &J, &I, &beta2, &inv_bc2, &eps };
        launch(e, e->rc_ema_upd, 1, 1, 256, 1, rargs);
        return;
    }
    if (c->use_cublas) {
        float alpha = 1.f;
        float beta = (dw_mode == 1 || dw_mode == 2) ? 1.f : 0.f;
        e->cublasSgemm(e->blas_handle, CUBLAS_OP_N, CUBLAS_OP_T, (int)I, (int)J, (int)R,
                       &alpha, (const float*)A, (int)I, (const float*)dY, (int)J, &beta, (float*)mat->dW, (int)I);
        e->launch_count++;
    } else {
        uint64_t dW = mat->dW, rs = mat->r_sq, cs = mat->c_sq;
        uint32_t m_arg = (c->opt_mode == 0) ? ((dw_mode == 1 || dw_mode == 2) ? 1u : 3u) : dw_mode;
        void* args[] = { &dY, &A, &dW, &rs, &cs, &R, &J, &I, &m_arg };
        launch(e, e->gemm32_dw_sq, (I + 63) / 64, (J + 63) / 64, 16, 16, args);
    }
}

static void opt_mat2d(Engine* e, const StepCtx* c, const Mat2D* mat,
                      float lr, float beta1, float beta2, float inv_bc1, float inv_bc2, float eps, float wd, float clip) {
    if (c->opt_mode == 2 && c->k_loops == 1 && !c->use_cublas) {
        // Already updated IN-PLACE inside rgpu_gemm32_dw_zerodw_opt! ZERO extra launch!
        return;
    }
    uint32_t J = mat->J, I = mat->I, N = J * I;
    if (c->opt_mode == 0) {
        uint64_t W = mat->W, dW = mat->dW, M = mat->M, V = mat->V;
        void* args[] = { &W, &dW, &M, &V, &N, &lr, &beta1, &beta2, &inv_bc1, &inv_bc2, &eps, &wd, &clip };
        launch(e, e->adamw_1d_zero, (N + 255) / 256, 1, 256, 1, args);
    } else {
        uint64_t W = mat->W, dW = mat->dW, M = mat->M, re = mat->r_ema, ce = mat->c_ema, rs = mat->r_sq, cs = mat->c_sq, imr = mat->inv_mr;
        void* rargs[] = { &re, &ce, &rs, &cs, &imr, &J, &I, &beta2, &inv_bc2, &eps };
        launch(e, e->rc_ema_upd, 1, 1, 256, 1, rargs);
        void* uargs[] = { &W, &dW, &M, &re, &ce, &imr, &J, &I, &lr, &beta1, &inv_bc1, &eps, &wd, &clip };
        launch(e, e->factored_2d, (N + 255) / 256, 1, 256, 1, uargs);
    }
}

static void opt_p1d(Engine* e, const Param1D* p,
                    float lr, float beta1, float beta2, float inv_bc1, float inv_bc2, float eps, float wd_base, float clip) {
    uint64_t W = p->W, dW = p->dW, M = p->M, V = p->V;
    uint32_t N = p->N;
    float wd = wd_base * p->wd_mult;
    void* args[] = { &W, &dW, &M, &V, &N, &lr, &beta1, &beta2, &inv_bc1, &inv_bc2, &eps, &wd, &clip };
    launch(e, e->adamw_1d_zero, (N + 255) / 256, 1, 256, 1, args);
}

// Forward pass (used by BOTH training and held-out eval with ZERO PyTorch ops!)
void gpu_forward_loss(void* eng_ptr, const StepCtx* c, uint64_t inp_ptr, uint64_t tgt_ptr, uint64_t loss_ptr) {
    Engine* e = (Engine*)eng_ptr;
    uint32_t B = c->B, T = c->T, D = c->D, FF = c->FF, H = c->H, hd = c->hd, V = c->V;
    uint32_t R = B * T, BH = B * H, half = hd / 2, ND = R * D, NF = R * FF, NQ = R * H * hd;
    uint32_t n_eff = c->n_unique * c->k_loops;
    float ln_eps = 1e-5f;
    float inv_s = 1.0f / sqrtf((float)hd);
    uint32_t is_causal = 1;
    uint32_t zero_dir = 0;

    // 1. Embedding forward -> caches[0].x_in
    {
        uint64_t tab = c->emb.W, out = c->caches[0].x_in;
        void* args[] = { &tab, &inp_ptr, &out, &R, &D };
        launch(e, e->emb_fwd, (ND + 255) / 256, 1, 256, 1, args);
    }

    // 2. Transformer layers (standard 4L OR K=2 looped weight-sharing!)
    for (uint32_t l = 0; l < n_eff; ++l) {
        const BlockParams* blk = &c->blocks[l % c->n_unique];
        const LayerCache* lc = &c->caches[l];
        uint64_t x_out = (l + 1 < n_eff) ? c->caches[l + 1].x_in : c->x_final;

        // Warp-Coalesced LN1
        {
            uint64_t x = lc->x_in, g = blk->n1_g.W, b = blk->n1_b.W, y = lc->x_n1, m = lc->m1, rs = lc->rs1;
            void* args[] = { &x, &g, &b, &y, &m, &rs, &R, &D, &ln_eps };
            launch(e, e->ln_warp_fwd, (R + 3) / 4, 1, 32, 4, args);
        }
        // QKV GEMM
        do_gemm_fwd(e, (int)c->use_cublas, lc->x_n1, blk->w_qkv.W, c->buf_qkv, R, D, 3 * D);
        // Split QKV -> buf_Q0, buf_K0, lc->V
        {
            uint64_t qkv = c->buf_qkv, Q0 = c->buf_Q0, K0 = c->buf_K0, Vp = lc->V;
            void* args[] = { &qkv, &Q0, &K0, &Vp, &B, &T, &H, &hd };
            launch(e, e->split_qkv, (NQ + 255) / 256, 1, 256, 1, args);
        }
        // RoPE Q, K
        {
            uint32_t tot = BH * T * half;
            uint64_t Q0 = c->buf_Q0, K0 = c->buf_K0, Q = lc->Q, K = lc->K, ct = c->cos_t, st = c->sin_t;
            void* a1[] = { &Q0, &ct, &st, &Q, &BH, &T, &half };
            launch(e, e->rope_fwd, (tot + 255) / 256, 1, 256, 1, a1);
            void* a2[] = { &K0, &ct, &st, &K, &BH, &T, &half };
            launch(e, e->rope_fwd, (tot + 255) / 256, 1, 256, 1, a2);
        }
        // 4-Warp Flash-SDPA Forward (lc->P holds O(T) logsumexp L[B,H,T]!)
        {
            uint64_t Q = lc->Q, K = lc->K, Vp = lc->V, O = lc->O, L = lc->P;
            void* args[] = { &Q, &K, &Vp, &O, &L, &BH, &T, &inv_s, &is_causal };
            launch(e, e->flash_sdpa_fwd, (T + 3) / 4, BH, 32, 4, args);
        }
        // Merge heads O -> O_flat
        {
            uint64_t O = lc->O, Of = lc->O_flat;
            void* args[] = { &O, &Of, &B, &H, &T, &hd, &zero_dir };
            launch(e, e->bhtd_bthd, (NQ + 255) / 256, 1, 256, 1, args);
        }
        // Out proj + Residual 1 (out-of-place add_out: ZERO x.clone()!)
        do_gemm_fwd(e, (int)c->use_cublas, lc->O_flat, blk->w_out.W, c->buf_attn_out, R, D, D);
        {
            uint64_t dst = lc->x1, a = lc->x_in, b = c->buf_attn_out;
            void* args[] = { &dst, &a, &b, &ND };
            launch(e, e->add_out, (ND + 255) / 256, 1, 256, 1, args);
        }
        // Warp-Coalesced LN2
        {
            uint64_t x = lc->x1, g = blk->n2_g.W, b = blk->n2_b.W, y = lc->x_n2, m = lc->m2, rs = lc->rs2;
            void* args[] = { &x, &g, &b, &y, &m, &rs, &R, &D, &ln_eps };
            launch(e, e->ln_warp_fwd, (R + 3) / 4, 1, 32, 4, args);
        }
        // MLP Up -> GELU -> MLP Down -> Residual 2
        do_gemm_fwd(e, (int)c->use_cublas, lc->x_n2, blk->w_up.W, lc->h_up, R, D, FF);
        {
            uint64_t hu = lc->h_up, ha = lc->h_act;
            void* args[] = { &hu, &ha, &NF };
            launch(e, e->gelu_fwd, (NF + 255) / 256, 1, 256, 1, args);
        }
        do_gemm_fwd(e, (int)c->use_cublas, lc->h_act, blk->w_down.W, c->buf_mlp_out, R, FF, D);
        {
            uint64_t a = lc->x1, b = c->buf_mlp_out;
            void* args[] = { &x_out, &a, &b, &ND };
            launch(e, e->add_out, (ND + 255) / 256, 1, 256, 1, args);
        }
    }

    // 3. Final Warp-LN + LM Head + Fused CE Fwd/Bwd
    {
        uint64_t x = c->x_final, g = c->lnf_g.W, b = c->lnf_b.W, y = c->x_lnf, m = c->mf, rs = c->rsf;
        void* args[] = { &x, &g, &b, &y, &m, &rs, &R, &D, &ln_eps };
        launch(e, e->ln_warp_fwd, (R + 3) / 4, 1, 32, 4, args);
    }
    do_gemm_fwd(e, (int)c->use_cublas, c->x_lnf, c->lm_head.W, c->logits, R, D, V);
    e->cuMemsetD32Async((CUdeviceptr)loss_ptr, 0, 1, NULL);
    {
        uint64_t lg = c->logits, dl = c->dlogits, m_null = 0;
        float inv_cnt = 1.0f / (float)R;
        void* args[] = { &lg, &tgt_ptr, &m_null, &dl, &loss_ptr, &R, &V, &inv_cnt };
        launch(e, e->ce_fwd_bwd, (R + 63) / 64, 1, 64, 1, args);
    }
}

// Complete training step (Forward + Backward + Fused Optimizer) in ONE C call!
void gpu_train_step(
    void* eng_ptr, const StepCtx* c, uint64_t inp_ptr, uint64_t tgt_ptr, uint64_t loss_ptr,
    uint32_t step_t, float lr, float beta1, float beta2, float eps, float wd, float clip
) {
    Engine* e = (Engine*)eng_ptr;
    uint32_t B = c->B, T = c->T, D = c->D, FF = c->FF, H = c->H, hd = c->hd, V = c->V;
    uint32_t R = B * T, BH = B * H, half = hd / 2, ND = R * D, NF = R * FF, NQ = R * H * hd;
    uint32_t n_eff = c->n_unique * c->k_loops;
    float inv_s = 1.0f / sqrtf((float)hd);
    uint32_t is_causal = 1, one_dir = 1;
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)step_t));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)step_t));

    // Forward + CE Loss & dlogits
    gpu_forward_loss(eng_ptr, c, inp_ptr, tgt_ptr, loss_ptr);

    // Backward through LM Head & Final LN
    do_gemm_dx(e, (int)c->use_cublas, c->dlogits, c->lm_head.W, c->buf_dx_n, R, V, D);
    do_gemm_dw_and_maybe_opt(e, c, &c->lm_head, c->dlogits, c->x_lnf, R, 0, step_t, lr, beta1, inv_bc1, beta2, inv_bc2, eps, wd, clip);

    uint64_t cur_dy = c->buf_dy_a;
    uint64_t nxt_dy = c->buf_dy_b;
    {
        uint64_t dy = c->buf_dx_n, x = c->x_final, g = c->lnf_g.W, m = c->mf, rs = c->rsf, dg = c->lnf_g.dW, db = c->lnf_b.dW;
        void* a1[] = { &dy, &x, &g, &m, &rs, &cur_dy, &R, &D };
        launch(e, e->ln_warp_bwd_dx, (R + 3) / 4, 1, 32, 4, a1);
        void* a2[] = { &dy, &x, &m, &rs, &dg, &db, &R, &D };
        launch(e, e->ln_tiled_bwd_dgdb, (D + 31) / 32, 16, 32, 1, a2);
    }

    // Backward through layers l = n_eff - 1 .. 0
    for (int li = (int)n_eff - 1; li >= 0; --li) {
        uint32_t l = (uint32_t)li;
        uint32_t bid = l % c->n_unique;
        const BlockParams* blk = &c->blocks[bid];
        const LayerCache* lc = &c->caches[l];

        uint32_t dw_mode = 0;
        if (c->k_loops > 1) {
            if (l >= c->n_unique * (c->k_loops - 1)) dw_mode = 3;
            else if (l >= c->n_unique) dw_mode = 1;
            else dw_mode = 2;
        }

        // MLP Down: dx BEFORE dw_zerodw (uses old W!)
        do_gemm_dx(e, (int)c->use_cublas, cur_dy, blk->w_down.W, c->buf_dh_act, R, D, FF);
        do_gemm_dw_and_maybe_opt(e, c, &blk->w_down, cur_dy, lc->h_act, R, dw_mode, step_t, lr, beta1, inv_bc1, beta2, inv_bc2, eps, wd, clip);

        // GELU bwd
        {
            uint64_t dha = c->buf_dh_act, hu = lc->h_up, dhu = c->buf_dh_up;
            void* args[] = { &dha, &hu, &dhu, &NF };
            launch(e, e->gelu_bwd, (NF + 255) / 256, 1, 256, 1, args);
        }
        // MLP Up: dx BEFORE dw_zerodw
        do_gemm_dx(e, (int)c->use_cublas, c->buf_dh_up, blk->w_up.W, c->buf_dx_n, R, FF, D);
        do_gemm_dw_and_maybe_opt(e, c, &blk->w_up, c->buf_dh_up, lc->x_n2, R, dw_mode, step_t, lr, beta1, inv_bc1, beta2, inv_bc2, eps, wd, clip);

        // LN2 bwd + residual add (nxt_dy = dx_ln2 + cur_dy)
        {
            uint64_t dy = c->buf_dx_n, x = lc->x1, g = blk->n2_g.W, m = lc->m2, rs = lc->rs2, dg = blk->n2_g.dW, db = blk->n2_b.dW;
            void* a1[] = { &dy, &x, &g, &m, &rs, &nxt_dy, &R, &D };
            launch(e, e->ln_warp_bwd_dx, (R + 3) / 4, 1, 32, 4, a1);
            void* a2[] = { &dy, &x, &m, &rs, &dg, &db, &R, &D };
            launch(e, e->ln_tiled_bwd_dgdb, (D + 31) / 32, 16, 32, 1, a2);
            void* a3[] = { &nxt_dy, &cur_dy, &ND };
            launch(e, e->add_inplace, (ND + 255) / 256, 1, 256, 1, a3);
        }

        // Out proj: dx BEFORE dw_zerodw
        do_gemm_dx(e, (int)c->use_cublas, nxt_dy, blk->w_out.W, c->buf_dO_flat, R, D, D);
        do_gemm_dw_and_maybe_opt(e, c, &blk->w_out, nxt_dy, lc->O_flat, R, dw_mode, step_t, lr, beta1, inv_bc1, beta2, inv_bc2, eps, wd, clip);

        // Unmerge heads -> 4-Warp Flash-SDPA bwd -> RoPE bwd -> Merge QKV
        {
            uint64_t dOf = c->buf_dO_flat, dO = c->buf_dO;
            void* args[] = { &dOf, &dO, &B, &H, &T, &hd, &one_dir };
            launch(e, e->bhtd_bthd, (NQ + 255) / 256, 1, 256, 1, args);
        }
        {
            uint64_t Q = lc->Q, K = lc->K, Vp = lc->V, O = lc->O, dO = c->buf_dO;
            uint64_t L = lc->P, Dbuf = c->buf_dS;
            uint64_t dQ = c->buf_dQ, dK = c->buf_dK, dV = c->buf_dV;
            void* a1[] = { &Q, &K, &Vp, &O, &dO, &L, &Dbuf, &dQ, &BH, &T, &inv_s, &is_causal };
            launch(e, e->flash_sdpa_bwd_dq, (T + 3) / 4, BH, 32, 4, a1);
            void* a2[] = { &Q, &K, &Vp, &dO, &L, &Dbuf, &dK, &dV, &BH, &T, &inv_s, &is_causal };
            launch(e, e->flash_sdpa_bwd_dkv, (T + 3) / 4, BH, 32, 4, a2);
        }
        {
            uint32_t tot = BH * T * half;
            uint64_t dQ = c->buf_dQ, dK = c->buf_dK, dQ0 = c->buf_dQ0, dK0 = c->buf_dK0, ct = c->cos_t, st = c->sin_t;
            void* a1[] = { &dQ, &ct, &st, &dQ0, &BH, &T, &half };
            launch(e, e->rope_bwd, (tot + 255) / 256, 1, 256, 1, a1);
            void* a2[] = { &dK, &ct, &st, &dK0, &BH, &T, &half };
            launch(e, e->rope_bwd, (tot + 255) / 256, 1, 256, 1, a2);
        }
        {
            uint64_t dQ0 = c->buf_dQ0, dK0 = c->buf_dK0, dV = c->buf_dV, dqkv = c->buf_dqkv;
            void* args[] = { &dQ0, &dK0, &dV, &dqkv, &B, &T, &H, &hd };
            launch(e, e->merge_qkv_bwd, (NQ + 255) / 256, 1, 256, 1, args);
        }

        // QKV proj: dx BEFORE dw_zerodw
        do_gemm_dx(e, (int)c->use_cublas, c->buf_dqkv, blk->w_qkv.W, c->buf_dx_n, R, 3 * D, D);
        do_gemm_dw_and_maybe_opt(e, c, &blk->w_qkv, c->buf_dqkv, lc->x_n1, R, dw_mode, step_t, lr, beta1, inv_bc1, beta2, inv_bc2, eps, wd, clip);

        // LN1 bwd + residual add (cur_dy = dx_ln1 + nxt_dy)
        {
            uint64_t dy = c->buf_dx_n, x = lc->x_in, g = blk->n1_g.W, m = lc->m1, rs = lc->rs1, dg = blk->n1_g.dW, db = blk->n1_b.dW;
            void* a1[] = { &dy, &x, &g, &m, &rs, &cur_dy, &R, &D };
            launch(e, e->ln_warp_bwd_dx, (R + 3) / 4, 1, 32, 4, a1);
            void* a2[] = { &dy, &x, &m, &rs, &dg, &db, &R, &D };
            launch(e, e->ln_tiled_bwd_dgdb, (D + 31) / 32, 16, 32, 1, a2);
            void* a3[] = { &cur_dy, &nxt_dy, &ND };
            launch(e, e->add_inplace, (ND + 255) / 256, 1, 256, 1, a3);
        }
    }

    // Embedding backward scatter-add
    {
        uint64_t dtab = c->emb.dW;
        void* args[] = { &cur_dy, &inp_ptr, &dtab, &R, &D };
        launch(e, e->emb_bwd, (ND + 255) / 256, 1, 256, 1, args);
    }

    // Optimizer updates (in Zero-dW k_loops==1 mode, ALL 2D matrices are ALREADY updated in-place -> 0 launches!)
    opt_mat2d(e, c, &c->lm_head, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
    opt_p1d(e, &c->lnf_g, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
    opt_p1d(e, &c->lnf_b, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
    opt_p1d(e, &c->emb, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
    for (uint32_t b = 0; b < c->n_unique; ++b) {
        const BlockParams* blk = &c->blocks[b];
        opt_mat2d(e, c, &blk->w_qkv,  lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
        opt_mat2d(e, c, &blk->w_out,  lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
        opt_mat2d(e, c, &blk->w_up,   lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
        opt_mat2d(e, c, &blk->w_down, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
        opt_p1d(e, &blk->n1_g, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
        opt_p1d(e, &blk->n1_b, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
        opt_p1d(e, &blk->n2_g, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
        opt_p1d(e, &blk->n2_b, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, clip);
    }
}
