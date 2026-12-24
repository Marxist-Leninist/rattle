// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "weighted_model.hpp"
#include <chrono>
#include <set>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#define CU_CALL __stdcall
#define NV_CALL __cdecl
#else
#include <dlfcn.h>
#define CU_CALL
#endif

// ============================================================
// Hardware Self-Guard (thermal, VRAM, host RAM, foreign proc)
// ============================================================
struct GuardSnap {
    uint64_t memFreeKiB = 0;
    uint64_t procKiB = 0;
    unsigned boardMiB = 0;
    unsigned gpuUtil = 0;
    unsigned tempC = 0;
    bool foreign = false;
    double elapsed = 0.0;
};

#ifdef _WIN32
class ScaledDeviceGuard {
    using Handle = void*;
    struct Mem { uint64_t total, free, used; };
    struct Util { unsigned gpu, mem; };
    struct Proc { unsigned pid; uint64_t used; unsigned gi, ci; };
    HMODULE lib = nullptr;
    Handle gpu = nullptr;
    int (NV_CALL *init)() = nullptr;
    int (NV_CALL *shutdown)() = nullptr;
    int (NV_CALL *handle)(unsigned, Handle*) = nullptr;
    int (NV_CALL *memory)(Handle, Mem*) = nullptr;
    int (NV_CALL *util)(Handle, Util*) = nullptr;
    int (NV_CALL *temp)(Handle, unsigned, unsigned*) = nullptr;
    int (NV_CALL *procs)(Handle, unsigned*, Proc*) = nullptr;
    int (NV_CALL *name)(Handle, char*, unsigned) = nullptr;
    std::set<unsigned> baseline;
    std::chrono::steady_clock::time_point t0;

    template<class F> void sym(F& out, const char* n) {
        auto p = GetProcAddress(lib, n);
        if (!p) throw std::runtime_error(std::string("NVML missing ") + n);
        std::memcpy(&out, &p, sizeof(out));
    }
    void chk(int rc, const char* n) {
        if (rc) throw std::runtime_error(std::string("NVML ") + n + " rc=" + std::to_string(rc));
    }
    std::set<unsigned> list_procs() {
        Proc p[256]{}; unsigned n = 256;
        chk(procs(gpu, &n, p), "procs");
        std::set<unsigned> ids;
        for (unsigned i = 0; i < n && i < 256; ++i) ids.insert(p[i].pid);
        return ids;
    }
    GuardSnap read(bool checkForeign) {
        MEMORYSTATUSEX m{}; m.dwLength = sizeof(m);
        if (!GlobalMemoryStatusEx(&m)) throw std::runtime_error("host mem");
        PROCESS_MEMORY_COUNTERS r{}; r.cb = sizeof(r);
        if (!GetProcessMemoryInfo(GetCurrentProcess(), &r, sizeof(r))) throw std::runtime_error("proc mem");
        Mem g{}; Util u{}; unsigned c = 0;
        chk(memory(gpu, &g), "mem"); chk(util(gpu, &u), "util"); chk(temp(gpu, 0, &c), "temp");
        auto cur = list_procs();
        bool foreign = false;
        for (auto pid : cur) if (pid != GetCurrentProcessId() && !baseline.count(pid)) foreign = true;
        if (g.total < 5ull * 1024 * 1024 * 1024 || g.total > 7ull * 1024 * 1024 * 1024)
            throw std::runtime_error("unexpected GPU capacity");
        return {
            m.ullAvailPhys / 1024,
            r.PeakWorkingSetSize / 1024,
            unsigned((g.used + 1048575) / 1048576),
            u.gpu, c, checkForeign && foreign,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
        };
    }
    static bool admit(const GuardSnap& s) {
        return s.memFreeKiB >= 2000000 && s.boardMiB <= 1600 && s.gpuUtil <= 35 && s.tempC <= 74 && !s.foreign;
    }
    static bool ok_runtime(const GuardSnap& s) {
        return s.memFreeKiB >= 1500000 && s.boardMiB <= 1800 && s.tempC <= 80 && !s.foreign && s.elapsed <= 300.0;
    }
public:
    unsigned peakMiB = 0, maxC = 0;
    uint64_t peakKiB = 0;
    ScaledDeviceGuard() : t0(std::chrono::steady_clock::now()) {
        lib = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib) lib = LoadLibraryExA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib) throw std::runtime_error("NVML unavailable");
        sym(init, "nvmlInit_v2"); sym(shutdown, "nvmlShutdown"); sym(handle, "nvmlDeviceGetHandleByIndex_v2");
        sym(memory, "nvmlDeviceGetMemoryInfo"); sym(util, "nvmlDeviceGetUtilizationRates");
        sym(temp, "nvmlDeviceGetTemperature"); sym(procs, "nvmlDeviceGetComputeRunningProcesses_v3"); sym(name, "nvmlDeviceGetName");
        chk(init(), "init"); chk(handle(0, &gpu), "handle");
        char model[96]{}; chk(name(gpu, model, sizeof(model)), "name");
        if (std::string(model).find("RTX 2060") == std::string::npos) throw std::runtime_error("unexpected GPU");
        baseline = list_procs();
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
        auto s = read(false);
        if (!admit(s)) throw std::runtime_error("initial admission refused mem=" + std::to_string(s.memFreeKiB) + " mib=" + std::to_string(s.boardMiB) + " temp=" + std::to_string(s.tempC));
        Sleep(400);
        s = read(true);
        if (!admit(s)) throw std::runtime_error("second admission refused");
        peakMiB = s.boardMiB; maxC = s.tempC; peakKiB = s.procKiB;
        std::cerr << "SELF_GUARD_ADMITTED memFreeKiB=" << s.memFreeKiB << " gpuMiB=" << s.boardMiB << " tempC=" << s.tempC << " baselinePIDs=" << baseline.size() << "\n";
    }
    ~ScaledDeviceGuard() { if (shutdown) shutdown(); if (lib) FreeLibrary(lib); }
    void check() {
        auto s = read(true);
        peakMiB = std::max(peakMiB, s.boardMiB);
        maxC = std::max(maxC, s.tempC);
        peakKiB = std::max(peakKiB, s.procKiB);
        if (!ok_runtime(s)) throw std::runtime_error("runtime guard refused mem=" + std::to_string(s.memFreeKiB) + " mib=" + std::to_string(s.boardMiB) + " temp=" + std::to_string(s.tempC) + " foreign=" + std::to_string(s.foreign));
    }
};
#else
class ScaledDeviceGuard {
public:
    unsigned peakMiB = 0, maxC = 0;
    uint64_t peakKiB = 0;
    void check() {}
};
#endif

// ============================================================
// Dynamic CUDA Driver Loader (Zero CUDA SDK dependency)
// ============================================================
struct CudaDriver {
    using ptr = uint64_t;
    using Handle = void*;
    void* lib = nullptr;
    Handle ctx = nullptr;

    int (CU_CALL *init)(unsigned) = nullptr;
    int (CU_CALL *devget)(int*, int) = nullptr;
    int (CU_CALL *ctxcreate)(Handle*, unsigned, int) = nullptr;
    int (CU_CALL *ctxdestroy)(Handle) = nullptr;
    int (CU_CALL *modload)(Handle*, const char*) = nullptr;
    int (CU_CALL *modunload)(Handle) = nullptr;
    int (CU_CALL *getfun)(Handle*, Handle, const char*) = nullptr;
    int (CU_CALL *alloc)(ptr*, size_t) = nullptr;
    int (CU_CALL *freefn)(ptr) = nullptr;
    int (CU_CALL *htod)(ptr, const void*, size_t) = nullptr;
    int (CU_CALL *dtoh)(void*, ptr, size_t) = nullptr;
    int (CU_CALL *launch)(Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Handle, void**, void**) = nullptr;
    int (CU_CALL *sync)() = nullptr;
    int (CU_CALL *meminfo)(size_t*, size_t*) = nullptr;
    int (CU_CALL *getattr)(int*, int, int) = nullptr;

    template<class F> void sym(F& f, const char* n) {
#ifdef _WIN32
        auto raw = GetProcAddress((HMODULE)lib, n);
#else
        auto raw = dlsym(lib, n);
#endif
        req(raw != nullptr, n);
        std::memcpy(&f, &raw, sizeof(f));
    }
    static void check(int rc, const char* n) {
        if (rc) throw std::runtime_error(std::string(n) + " CUDA rc=" + std::to_string(rc));
    }
    CudaDriver() {
#ifdef _WIN32
        lib = (void*)LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
        req(lib != nullptr, "CUDA driver unavailable");
        sym(init, "cuInit"); sym(devget, "cuDeviceGet"); sym(ctxcreate, "cuCtxCreate_v2");
        sym(ctxdestroy, "cuCtxDestroy_v2"); sym(modload, "cuModuleLoad"); sym(modunload, "cuModuleUnload");
        sym(getfun, "cuModuleGetFunction"); sym(alloc, "cuMemAlloc_v2"); sym(freefn, "cuMemFree_v2");
        sym(htod, "cuMemcpyHtoD_v2"); sym(dtoh, "cuMemcpyDtoH_v2"); sym(launch, "cuLaunchKernel");
        sym(sync, "cuCtxSynchronize"); sym(meminfo, "cuMemGetInfo_v2"); sym(getattr, "cuDeviceGetAttribute");
        check(init(0), "cuInit");
        int dev = 0; check(devget(&dev, 0), "cuDeviceGet");
        int maj = 0, min = 0;
        check(getattr(&maj, 75, dev), "major"); check(getattr(&min, 76, dev), "minor");
        req(maj == 7 && min == 5, "only verified sm75 RTX 2060 allowed");
        check(ctxcreate(&ctx, 0, dev), "ctxcreate");
        size_t avail = 0, total = 0; check(meminfo(&avail, &total), "meminfo");
        req(avail > 1024ull * 1024 * 1024, "GPU VRAM admission <1GiB");
    }
    ~CudaDriver() {
        if (ctx) ctxdestroy(ctx);
#ifdef _WIN32
        if (lib) FreeLibrary((HMODULE)lib);
#else
        if (lib) dlclose(lib);
#endif
    }
};

// ============================================================
// GPU-Resident 4-Layer W=128 T=256 Engine (Dyadic OR Transformer)
// ============================================================
class ScaledGPUEngine {
    using ptr = CudaDriver::ptr;
    using Handle = CudaDriver::Handle;

    CudaDriver& d;
    int mode; // 0 = dyadic (Rattle mixer), 1 = transformer (4-head causal attention)
    int maxB;
    Handle mod_rf = nullptr, mod_rb = nullptr, mod_rtg = nullptr, mod_ra = nullptr, mod_nn = nullptr;
    Handle fn_rf = nullptr, fn_rb = nullptr, fn_rtg = nullptr, fn_ra = nullptr;
    Handle fn_gemm_nt = nullptr, fn_gemm_nn = nullptr, fn_gemm_tn = nullptr, fn_bias_g = nullptr;
    Handle fn_zero = nullptr, fn_fill = nullptr, fn_add_ip = nullptr, fn_add_out = nullptr;
    Handle fn_emb_f = nullptr, fn_emb_b = nullptr;
    Handle fn_ln_f = nullptr, fn_ln_dx = nullptr, fn_ln_dp = nullptr;
    Handle fn_gelu_f = nullptr, fn_gelu_b = nullptr;
    Handle fn_dsplit = nullptr, fn_dmerge = nullptr;
    Handle fn_attn_f = nullptr, fn_attn_b1 = nullptr, fn_attn_b2 = nullptr, fn_rope = nullptr;
    Handle fn_ce = nullptr, fn_gnorm = nullptr, fn_scale = nullptr, fn_vadam = nullptr;

    std::vector<ptr> owned;
    ptr p = 0, dp = 0, m = 0, v = 0, po = 0, mo = 0, vo = 0, pos = 0;
    ptr d_x = 0, d_mask = 0;
    ptr z_in[L]{}, ln1_y[L]{}, ln1_xh[L]{}, ln1_inv[L]{}, mix3[L]{}, u_buf[L]{};
    ptr loc[L]{}, val[L]{}, gate[L]{}, attn[L]{};
    ptr z_mid[L]{}, ln2_y[L]{}, ln2_xh[L]{}, ln2_inv[L]{}, ff_pre[L]{}, ff_act[L]{};
    ptr z_out = 0, fln_y = 0, fln_xh = 0, fln_inv = 0, logits = 0;
    ptr dlogits = 0, row_nll = 0, row_acc = 0;
    ptr dz = 0, dz_tmp = 0, du = 0, dl = 0, dv = 0, dg = 0, dmix3 = 0, dff_act = 0, dff_pre = 0, prj_tmp = 0;
    ptr attn_dS = 0, d_rcos = 0, d_rsin = 0, partial_norm = 0, bad_flag = 0;

    ptr alloc_bytes(size_t bytes) {
        ptr q = 0;
        CudaDriver::check(d.alloc(&q, bytes), "cuMemAlloc");
        owned.push_back(q);
        total_alloc += bytes;
        return q;
    }
    void put(ptr dst, const void* src, size_t bytes) {
        CudaDriver::check(d.htod(dst, src, bytes), "htod");
        htod_bytes += bytes;
    }
    void get(void* dst, ptr src, size_t bytes) {
        CudaDriver::check(d.dtoh(dst, src, bytes), "dtoh");
        dtoh_bytes += bytes;
    }
    Handle sym_nn(const char* name) {
        Handle h = nullptr;
        CudaDriver::check(d.getfun(&h, mod_nn, name), name);
        return h;
    }
    void launch1d(Handle fn, unsigned n, void** args, unsigned bs = 256) {
        unsigned g = (n + bs - 1) / bs;
        if (g == 0) return;
        CudaDriver::check(d.launch(fn, g, 1, 1, bs, 1, 1, 0, nullptr, args, nullptr), "launch1d");
        gpu_launches++;
    }
    void launch2d(Handle fn, unsigned gx, unsigned gy, void** args) {
        if (gx == 0 || gy == 0) return;
        CudaDriver::check(d.launch(fn, gx, gy, 1, 16, 16, 1, 0, nullptr, args, nullptr), "launch2d");
        gpu_launches++;
    }
    void launch_blocks(Handle fn, unsigned gx, unsigned bs, void** args) {
        if (gx == 0) return;
        CudaDriver::check(d.launch(fn, gx, 1, 1, bs, 1, 1, 0, nullptr, args, nullptr), "launch_blocks");
        gpu_launches++;
    }
    void zero(ptr dst, unsigned n) {
        void* a[] = {&dst, &n};
        launch1d(fn_zero, n, a);
    }
    void fill(ptr dst, unsigned n, float fv) {
        void* a[] = {&dst, &n, &fv};
        launch1d(fn_fill, n, a);
    }
    void gemm_nt(ptr X, ptr Wp, ptr bp, ptr Y, unsigned M, unsigned K, unsigned N) {
        void* a[] = {&X, &Wp, &bp, &Y, &M, &K, &N};
        launch2d(fn_gemm_nt, (N + 15) / 16, (M + 15) / 16, a);
    }
    void gemm_nn(ptr A, ptr Bp, ptr C, unsigned M, unsigned K, unsigned N, unsigned accum) {
        void* a[] = {&A, &Bp, &C, &M, &K, &N, &accum};
        launch2d(fn_gemm_nn, (N + 15) / 16, (M + 15) / 16, a);
    }
    void gemm_tn_acc(ptr dY, ptr X, ptr dW, unsigned M, unsigned Out, unsigned In) {
        void* a[] = {&dY, &X, &dW, &M, &Out, &In};
        launch2d(fn_gemm_tn, (In + 15) / 16, (Out + 15) / 16, a);
    }
    void bias_acc(ptr dY, ptr db, unsigned M, unsigned Out) {
        void* a[] = {&dY, &db, &M, &Out};
        launch1d(fn_bias_g, Out, a);
    }
    ptr p_off(int off) const { return p + (uint64_t)off * 4ull; }
    ptr dp_off(int off) const { return dp + (uint64_t)off * 4ull; }

public:
    uint64_t total_alloc = 0, htod_bytes = 0, dtoh_bytes = 0;
    uint64_t gpu_launches = 0, rattle_fwd_calls = 0, rattle_bwd_calls = 0, rattle_tg_calls = 0, rattle_adam_calls = 0;

    ScaledGPUEngine(CudaDriver& drv, int mode_, int maxB_, const std::string& cubin_dir)
        : d(drv), mode(mode_), maxB(maxB_) {
        std::string sep = cubin_dir.empty() ? "" : (cubin_dir.back() == '/' || cubin_dir.back() == '\\' ? cubin_dir : cubin_dir + "/");
        CudaDriver::check(d.modload(&mod_rf, (sep + "dyadic_weighted_fwd_sm75.cubin").c_str()), "load rattle wfwd");
        CudaDriver::check(d.getfun(&fn_rf, mod_rf, "dyadic_weighted_fwd_f32_t256_w128"), "sym rattle wfwd");
        CudaDriver::check(d.modload(&mod_rb, (sep + "dyadic_weighted_bwd_sm75.cubin").c_str()), "load rattle wbwd");
        CudaDriver::check(d.getfun(&fn_rb, mod_rb, "dyadic_weighted_bwd_f32_t256_w128"), "sym rattle wbwd");
        CudaDriver::check(d.modload(&mod_rtg, (sep + "dyadic_tap_grad_sm75.cubin").c_str()), "load rattle wtg");
        CudaDriver::check(d.getfun(&fn_rtg, mod_rtg, "dyadic_tap_grad_f32_t256_w128"), "sym rattle wtg");
        CudaDriver::check(d.modload(&mod_ra, (sep + "adamw_weighted_sm75.cubin").c_str()), "load rattle wadamw");
        CudaDriver::check(d.getfun(&fn_ra, mod_ra, "adamw_step_f32_n567040"), "sym rattle wadamw");
        CudaDriver::check(d.modload(&mod_nn, (sep + "neural_rope_sm75.cubin").c_str()), "load neural");

        fn_gemm_nt = sym_nn("gemm_nt_bias"); fn_gemm_nn = sym_nn("gemm_nn");
        fn_gemm_tn = sym_nn("gemm_tn_acc"); fn_bias_g = sym_nn("bias_grad_acc");
        fn_zero = sym_nn("zero_f32"); fn_fill = sym_nn("fill_f32");
        fn_add_ip = sym_nn("add_inplace"); fn_add_out = sym_nn("add_out");
        fn_emb_f = sym_nn("embedding_fwd"); fn_emb_b = sym_nn("embedding_bwd");
        fn_ln_f = sym_nn("layernorm_fwd"); fn_ln_dx = sym_nn("layernorm_dx"); fn_ln_dp = sym_nn("layernorm_dp");
        fn_gelu_f = sym_nn("gelu_fwd"); fn_gelu_b = sym_nn("gelu_bwd");
        fn_dsplit = sym_nn("dyadic_split"); fn_dmerge = sym_nn("dyadic_merge_grad");
        fn_attn_f = sym_nn("attn_fwd"); fn_attn_b1 = sym_nn("attn_bwd_ds_dq"); fn_attn_b2 = sym_nn("attn_bwd_dk_dv"); fn_rope = sym_nn("rope_qk_apply");
        fn_ce = sym_nn("ce_loss_grad"); fn_gnorm = sym_nn("grad_norm_sq_blocks");
        fn_scale = sym_nn("scale_f32"); fn_vadam = sym_nn("verify_adam");

        size_t maxR = (size_t)maxB * T;
        p = alloc_bytes((size_t)P * 4); dp = alloc_bytes((size_t)P * 4);
        m = alloc_bytes((size_t)P * 4); v = alloc_bytes((size_t)P * 4);
        po = alloc_bytes((size_t)P * 4); mo = alloc_bytes((size_t)P * 4); vo = alloc_bytes((size_t)P * 4);
        pos = alloc_bytes((size_t)T * W * 4);
        d_x = alloc_bytes((size_t)maxB * (T + 1));
        d_mask = alloc_bytes(maxR * 4);

        for (int l = 0; l < L; ++l) {
            z_in[l] = alloc_bytes(maxR * W * 4);
            ln1_y[l] = alloc_bytes(maxR * W * 4);
            ln1_xh[l] = alloc_bytes(maxR * W * 4);
            ln1_inv[l] = alloc_bytes(maxR * 4);
            mix3[l] = alloc_bytes(maxR * 3 * W * 4);
            u_buf[l] = alloc_bytes(maxR * W * 4);
            if (layer_is_dyadic(mode, l)) {
                loc[l] = alloc_bytes(maxR * W * 4);
                val[l] = alloc_bytes(maxR * W * 4);
                gate[l] = alloc_bytes(maxR * W * 4);
            } else {
                attn[l] = alloc_bytes((size_t)maxB * NH * T * T * 4);
            }
            z_mid[l] = alloc_bytes(maxR * W * 4);
            ln2_y[l] = alloc_bytes(maxR * W * 4);
            ln2_xh[l] = alloc_bytes(maxR * W * 4);
            ln2_inv[l] = alloc_bytes(maxR * 4);
            ff_pre[l] = alloc_bytes(maxR * H * 4);
            ff_act[l] = alloc_bytes(maxR * H * 4);
        }
        z_out = alloc_bytes(maxR * W * 4);
        fln_y = alloc_bytes(maxR * W * 4); fln_xh = alloc_bytes(maxR * W * 4); fln_inv = alloc_bytes(maxR * 4);
        logits = alloc_bytes(maxR * V * 4);
        dlogits = alloc_bytes(maxR * V * 4);
        row_nll = alloc_bytes(maxR * 4); row_acc = alloc_bytes(maxR * 4);
        dz = alloc_bytes(maxR * W * 4); dz_tmp = alloc_bytes(maxR * W * 4);
        du = alloc_bytes(maxR * W * 4);
        if (mode_attn_mask(mode) != 15) {
            dl = alloc_bytes(maxR * W * 4); dv = alloc_bytes(maxR * W * 4); dg = alloc_bytes(maxR * W * 4);
        }
        if (mode_attn_mask(mode) != 0) {
            attn_dS = alloc_bytes((size_t)maxB * NH * T * T * 4);
        }
        dmix3 = alloc_bytes(maxR * 3 * W * 4);
        dff_act = alloc_bytes(maxR * H * 4); dff_pre = alloc_bytes(maxR * H * 4);
        prj_tmp = alloc_bytes(maxR * W * 4);
        partial_norm = alloc_bytes(2215 * 4);
        bad_flag = alloc_bytes(4);

        Vec pos_h = mode_uses_rope(mode) ? Vec(T * W, 0.f) : make_pos();
        put(pos, pos_h.data(), pos_h.size() * 4);
        Vec rcos_h, rsin_h;
        make_rope_tables(rcos_h, rsin_h);
        d_rcos = alloc_bytes(rcos_h.size() * 4);
        d_rsin = alloc_bytes(rsin_h.size() * 4);
        put(d_rcos, rcos_h.data(), rcos_h.size() * 4);
        put(d_rsin, rsin_h.data(), rsin_h.size() * 4);
    }

    ~ScaledGPUEngine() {
        for (ptr q : owned) if (q) d.freefn(q);
        if (mod_nn) d.modunload(mod_nn);
        if (mod_ra) d.modunload(mod_ra);
        if (mod_rtg) d.modunload(mod_rtg);
        if (mod_rb) d.modunload(mod_rb);
        if (mod_rf) d.modunload(mod_rf);
    }

    void load_state(const Vec& p_h, const Vec& m_h, const Vec& v_h) {
        req(p_h.size() == P && m_h.size() == P && v_h.size() == P, "state size");
        put(p, p_h.data(), (size_t)P * 4);
        put(m, m_h.data(), (size_t)P * 4);
        put(v, v_h.data(), (size_t)P * 4);
    }
    Vec read_p() { Vec x(P); get(x.data(), p, (size_t)P * 4); return x; }
    Vec read_dp() { Vec x(P); get(x.data(), dp, (size_t)P * 4); return x; }
    Vec read_m() { Vec x(P); get(x.data(), m, (size_t)P * 4); return x; }
    Vec read_v() { Vec x(P); get(x.data(), v, (size_t)P * 4); return x; }

    struct StepMetrics { double bpb = 0.0; double acc = 0.0; double mask_sum = 0.0; };

    StepMetrics forward_backward(const uint8_t* x_h, const float* mask_h, int B, bool do_backward, float clip_norm = 1.0f, bool read_metrics = true) {
        req(B > 0 && B <= maxB, "batch bounds");
        unsigned uB = (unsigned)B, uT = (unsigned)T, uW = (unsigned)W, uH = (unsigned)H, uNH = (unsigned)NH, uHD = (unsigned)HD;
        unsigned R = uB * uT;
        unsigned RW = R * uW;
        put(d_x, x_h, (size_t)B * (T + 1));

        double msum = 0.0;
        if (mask_h) {
            put(d_mask, mask_h, (size_t)R * 4);
            for (unsigned r = 0; r < R; ++r) msum += (double)mask_h[r];
        } else {
            msum = (double)R;
        }
        float inv_ms = msum > 0.0 ? (float)(1.0 / msum) : 0.f;

        // Embedding forward -> z_in[0]
        {
            ptr emb = p_off(E_OFF);
            void* a[] = {&d_x, &emb, &pos, &z_in[0], &uB, &uT, &uW};
            launch1d(fn_emb_f, RW, a);
        }

        // Layers 0..L-1
        for (int l = 0; l < L; ++l) {
            int lb = layer_base(l);
            ptr ln1w = p_off(lb + L_LN1_W), ln1b = p_off(lb + L_LN1_B);
            void* a_ln1[] = {&z_in[l], &ln1w, &ln1b, &ln1_y[l], &ln1_xh[l], &ln1_inv[l], &R, &uW};
            launch1d(fn_ln_f, R, a_ln1);

            gemm_nt(ln1_y[l], p_off(lb + L_MIX_W), p_off(lb + L_MIX_B), mix3[l], R, uW, 3 * uW);

            if (layer_is_dyadic(mode, l)) {
                void* a_sp[] = {&mix3[l], &loc[l], &val[l], &gate[l], &R, &uW};
                launch1d(fn_dsplit, RW, a_sp);
                // RATTLE-EMITTED SM75 WEIGHTED DYADIC FORWARD KERNEL
                ptr tapw = p_off(lb + L_TAP_W);
                void* a_rf[] = {&loc[l], &val[l], &gate[l], &tapw, &u_buf[l], &RW};
                launch1d(fn_rf, RW, a_rf, 256);
                rattle_fwd_calls++;
            } else {
                if (mode_uses_rope(mode)) {
                    unsigned inv0 = 0u;
                    void* a_rp[] = {&mix3[l], &d_rcos, &d_rsin, &R, &uT, &uW, &uNH, &uHD, &inv0};
                    launch1d(fn_rope, R * uNH * (uHD / 2), a_rp);
                }
                void* a_af[] = {&mix3[l], &attn[l], &u_buf[l], &uB, &uT, &uNH, &uHD};
                launch_blocks(fn_attn_f, uB * uNH * uT, 32, a_af);
            }

            gemm_nt(u_buf[l], p_off(lb + L_PRJ_W), p_off(lb + L_PRJ_B), prj_tmp, R, uW, uW);
            {
                void* a_add[] = {&z_in[l], &prj_tmp, &z_mid[l], &RW};
                launch1d(fn_add_out, RW, a_add);
            }

            ptr ln2w = p_off(lb + L_LN2_W), ln2b = p_off(lb + L_LN2_B);
            void* a_ln2[] = {&z_mid[l], &ln2w, &ln2b, &ln2_y[l], &ln2_xh[l], &ln2_inv[l], &R, &uW};
            launch1d(fn_ln_f, R, a_ln2);

            gemm_nt(ln2_y[l], p_off(lb + L_UP_W), p_off(lb + L_UP_B), ff_pre[l], R, uW, uH);
            {
                unsigned RH = R * uH;
                void* a_gf[] = {&ff_pre[l], &ff_act[l], &RH};
                launch1d(fn_gelu_f, RH, a_gf);
            }
            gemm_nt(ff_act[l], p_off(lb + L_DN_W), p_off(lb + L_DN_B), prj_tmp, R, uH, uW);
            ptr z_next = (l + 1 < L) ? z_in[l + 1] : z_out;
            {
                void* a_add2[] = {&z_mid[l], &prj_tmp, &z_next, &RW};
                launch1d(fn_add_out, RW, a_add2);
            }
        }

        // Final LN + Tied logits
        {
            ptr flnw = p_off(FLN_W), flnb = p_off(FLN_B);
            void* a_fln[] = {&z_out, &flnw, &flnb, &fln_y, &fln_xh, &fln_inv, &R, &uW};
            launch1d(fn_ln_f, R, a_fln);
        }
        gemm_nt(fln_y, p_off(E_OFF), 0, logits, R, uW, V);

        // Cross-entropy + optional grad
        {
            ptr mptr = mask_h ? d_mask : 0;
            unsigned wg = do_backward ? 1u : 0u;
            void* a_ce[] = {&logits, &d_x, &mptr, &dlogits, &row_nll, &row_acc, &uB, &uT, &inv_ms, &wg};
            launch1d(fn_ce, R, a_ce);
        }

        if (do_backward) {
            zero(dp, P);
            // Tied embedding output backward
            gemm_tn_acc(dlogits, fln_y, dp_off(E_OFF), R, V, uW);
            gemm_nn(dlogits, p_off(E_OFF), dz_tmp, R, V, uW, 0);
            // Final LN backward
            {
                ptr flnw = p_off(FLN_W), dflnw = dp_off(FLN_W), dflnb = dp_off(FLN_B);
                void* a_dx[] = {&fln_xh, &fln_inv, &dz_tmp, &flnw, &dz, &R, &uW};
                launch1d(fn_ln_dx, R, a_dx);
                void* a_dp[] = {&fln_xh, &dz_tmp, &dflnw, &dflnb, &R, &uW};
                launch1d(fn_ln_dp, uW, a_dp);
            }

            // Layers L-1..0
            for (int l = L - 1; l >= 0; --l) {
                int lb = layer_base(l);
                // FF down backward
                gemm_tn_acc(dz, ff_act[l], dp_off(lb + L_DN_W), R, uW, uH);
                bias_acc(dz, dp_off(lb + L_DN_B), R, uW);
                gemm_nn(dz, p_off(lb + L_DN_W), dff_act, R, uW, uH, 0);
                // GELU backward
                {
                    unsigned RH = R * uH;
                    void* a_gb[] = {&ff_pre[l], &dff_act, &dff_pre, &RH};
                    launch1d(fn_gelu_b, RH, a_gb);
                }
                // FF up backward
                gemm_tn_acc(dff_pre, ln2_y[l], dp_off(lb + L_UP_W), R, uH, uW);
                bias_acc(dff_pre, dp_off(lb + L_UP_B), R, uH);
                gemm_nn(dff_pre, p_off(lb + L_UP_W), dz_tmp, R, uH, uW, 0);
                // LN2 backward + residual add (dz becomes dz_mid)
                {
                    ptr ln2w = p_off(lb + L_LN2_W), dln2w = dp_off(lb + L_LN2_W), dln2b = dp_off(lb + L_LN2_B);
                    void* a_dx[] = {&ln2_xh[l], &ln2_inv[l], &dz_tmp, &ln2w, &prj_tmp, &R, &uW};
                    launch1d(fn_ln_dx, R, a_dx);
                    void* a_dp[] = {&ln2_xh[l], &dz_tmp, &dln2w, &dln2b, &R, &uW};
                    launch1d(fn_ln_dp, uW, a_dp);
                    void* a_add[] = {&dz, &prj_tmp, &RW};
                    launch1d(fn_add_ip, RW, a_add);
                }
                // Proj backward
                gemm_tn_acc(dz, u_buf[l], dp_off(lb + L_PRJ_W), R, uW, uW);
                bias_acc(dz, dp_off(lb + L_PRJ_B), R, uW);
                gemm_nn(dz, p_off(lb + L_PRJ_W), du, R, uW, uW, 0);

                // Mixer backward
                if (layer_is_dyadic(mode, l)) {
                    // RATTLE-EMITTED SM75 WEIGHTED DYADIC BACKWARD + RACE-FREE TAP GRAD KERNELS
                    ptr tapw = p_off(lb + L_TAP_W);
                    ptr dtapw = dp_off(lb + L_TAP_W);
                    void* a_rb[] = {&loc[l], &val[l], &gate[l], &tapw, &du, &dl, &dv, &dg, &RW};
                    launch1d(fn_rb, RW, a_rb, 256);
                    rattle_bwd_calls++;
                    void* a_rtg[] = {&val[l], &gate[l], &du, &dtapw, &RW};
                    launch_blocks(fn_rtg, 4, 256, a_rtg);
                    rattle_tg_calls++;
                    void* a_mg[] = {&dl, &dv, &dg, &dmix3, &R, &uW};
                    launch1d(fn_dmerge, RW, a_mg);
                } else {
                    void* a_ab1[] = {&mix3[l], &attn[l], &du, &attn_dS, &dmix3, &uB, &uT, &uNH, &uHD};
                    launch_blocks(fn_attn_b1, uB * uNH * uT, 32, a_ab1);
                    void* a_ab2[] = {&mix3[l], &attn[l], &attn_dS, &du, &dmix3, &uB, &uT, &uNH, &uHD};
                    launch_blocks(fn_attn_b2, uB * uNH * uT, 32, a_ab2);
                    if (mode_uses_rope(mode)) {
                        unsigned inv1 = 1u;
                        void* a_rpb[] = {&dmix3, &d_rcos, &d_rsin, &R, &uT, &uW, &uNH, &uHD, &inv1};
                        launch1d(fn_rope, R * uNH * (uHD / 2), a_rpb);
                    }
                }

                // Mix linear backward
                gemm_tn_acc(dmix3, ln1_y[l], dp_off(lb + L_MIX_W), R, 3 * uW, uW);
                bias_acc(dmix3, dp_off(lb + L_MIX_B), R, 3 * uW);
                gemm_nn(dmix3, p_off(lb + L_MIX_W), dz_tmp, R, 3 * uW, uW, 0);
                // LN1 backward + residual add (dz becomes dz_in[l])
                {
                    ptr ln1w = p_off(lb + L_LN1_W), dln1w = dp_off(lb + L_LN1_W), dln1b = dp_off(lb + L_LN1_B);
                    void* a_dx[] = {&ln1_xh[l], &ln1_inv[l], &dz_tmp, &ln1w, &prj_tmp, &R, &uW};
                    launch1d(fn_ln_dx, R, a_dx);
                    void* a_dp[] = {&ln1_xh[l], &dz_tmp, &dln1w, &dln1b, &R, &uW};
                    launch1d(fn_ln_dp, uW, a_dp);
                    void* a_add[] = {&dz, &prj_tmp, &RW};
                    launch1d(fn_add_ip, RW, a_add);
                }
            }

            // Embedding input backward (race-free over V*W)
            {
                ptr demb = dp_off(E_OFF);
                void* a_eb[] = {&d_x, &dz, &demb, &uB, &uT, &uW};
                launch1d(fn_emb_b, V * uW, a_eb);
            }

            // Global L2 gradient clipping
            if (clip_norm > 0.f) {
                unsigned uP = (unsigned)P;
                void* a_gn[] = {&dp, &partial_norm, &uP};
                launch1d(fn_gnorm, uP, a_gn, 256);
                std::vector<float> pnorm(2215);
                get(pnorm.data(), partial_norm, 2215 * 4);
                double ss = 0.0;
                for (float x : pnorm) ss += (double)x;
                float norm = (float)std::sqrt(ss);
                if (norm > clip_norm) {
                    float sc = clip_norm / norm;
                    void* a_sc[] = {&dp, &uP, &sc};
                    launch1d(fn_scale, uP, a_sc);
                }
            }
        }

        StepMetrics sm{};
        sm.mask_sum = msum;
        if (read_metrics) {
            Vec nll_h(R), acc_h(R);
            get(nll_h.data(), row_nll, (size_t)R * 4);
            get(acc_h.data(), row_acc, (size_t)R * 4);
            double ns = 0.0, as = 0.0;
            for (unsigned r = 0; r < R; ++r) { ns += nll_h[r]; as += acc_h[r]; }
            sm.bpb = (ns / std::max(1.0, msum)) / std::log(2.0);
            sm.acc = as / std::max(1.0, msum);
        }
        return sm;
    }

    void adam_step(int step, float lr) {
        req(step >= 1 && step <= 10000, "adam step out of proved range");
        float nanv = std::numeric_limits<float>::quiet_NaN();
        fill(po, P, nanv); fill(mo, P, nanv); fill(vo, P, nanv);
        uint32_t z = 0;
        put(bad_flag, &z, 4);

        uint32_t uP = (uint32_t)P, uS = (uint32_t)step;
        float decay = 1.f - lr * 0.01f;
        float beta2 = 0.999f, one_beta1 = 0.1f, one_beta2 = 0.001f;
        float step_size = (float)(lr / (1.0 - std::pow(0.9, step)));
        float bias2sqrt = (float)std::sqrt(1.0 - std::pow(0.999, step));
        float eps = 1e-8f;
        // RATTLE-EMITTED SM75 ADAMW KERNEL (identical for both Dyadic and Transformer!)
        void* a_ra[] = {&p, &dp, &m, &v, &po, &mo, &vo, &uP, &uS, &decay, &beta2, &one_beta1, &one_beta2, &step_size, &bias2sqrt, &eps};
        launch1d(fn_ra, uP, a_ra, 256);
        rattle_adam_calls++;

        // Verify all 562,944 sentinel-initialized output lanes are finite & v >= 0
        void* a_va[] = {&po, &mo, &vo, &bad_flag, &uP};
        launch1d(fn_vadam, uP, a_va, 256);
        uint32_t bad = 99;
        get(&bad, bad_flag, 4);
        req(bad == 0, "Rattle GPU AdamW outputs invalid/incomplete");
        std::swap(p, po); std::swap(m, mo); std::swap(v, vo);
    }

    void sync() { CudaDriver::check(d.sync(), "cuCtxSynchronize"); }
};
